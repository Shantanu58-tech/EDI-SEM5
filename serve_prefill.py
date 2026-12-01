"""Self-hosted HTTP service for dense FP16 attention prefill."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import os
import secrets
import time
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool
import torch

from prefill import EMBED_DIMS, naive_prefill, sdpa_prefill, strict_prefill, triton_prefill

CALLS = {"naive": naive_prefill, "sdpa": sdpa_prefill,
         "strict": strict_prefill, "triton": triton_prefill}
API_KEY = APIKeyHeader(name="X-API-Key", auto_error=False)


class Workload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch: int = Field(default=1, ge=1, le=8)
    tokens: int = Field(default=128, ge=1, le=1024)
    width: int = Field(default=64, description="Embedding width. Use 32, 64, or 128.")
    backend: Literal["strict", "triton", "naive", "sdpa"] = "strict"
    causal: bool = True

    @field_validator("width")
    @classmethod
    def supported_width(cls, value):
        if value not in EMBED_DIMS:
            raise ValueError("Width must be 32, 64, or 128.")
        return value

    @property
    def shape(self):
        return (self.batch, self.tokens, self.width)


@dataclass
class Totals:
    requests: int = 0
    input_tokens: int = 0
    server_ms: float = 0


class PrefillEngine:
    def __init__(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use a GPU runtime or select --device cpu.")
        self.device = torch.device(device)
        self.weights = {}
        self.backends = tuple(CALLS) if device == "cuda" else ("naive", "sdpa")
        self.gpu = torch.cuda.get_device_name(self.device) if device == "cuda" else None
        for width in EMBED_DIMS:
            generator = torch.Generator().manual_seed(width)
            self.weights[width] = tuple(
                (torch.randn(width, columns, generator=generator) / width**0.5)
                .to(device=self.device, dtype=torch.float16)
                for columns in (3 * width, width)
            )
        # Compile and warm the available backends before the service reports ready.
        for backend in self.backends:
            self.infer(Workload(tokens=16, backend=backend))

    @torch.inference_mode()
    def infer(self, work, payload=None):
        if payload is None:
            x = torch.randn(work.shape, generator=torch.Generator().manual_seed(0)).half()
        else:
            x = torch.frombuffer(payload, dtype=torch.float16).reshape(work.shape)
            if not torch.isfinite(x).all():
                raise ValueError("Input tensor must contain finite FP16 values.")
        x = x.to(self.device)
        backend = CALLS[work.backend]
        weights = self.weights[work.width]

        started = time.perf_counter()
        gpu_ms = None
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            y = backend(x, *weights, causal=work.causal)
            end.record()
            end.synchronize()
            gpu_ms = start.elapsed_time(end)
        else:
            y = backend(x, *weights, causal=work.causal)
        compute_ms = (time.perf_counter() - started) * 1000
        output = y.cpu()
        if not torch.isfinite(output).all():
            raise ValueError("Output tensor contains non-finite values.")
        if payload is None:
            mean = output.float().mean().item()
            return mean, compute_ms, gpu_ms
        return output.contiguous().numpy().astype("<f2", copy=False).tobytes(), compute_ms, gpu_ms


def create_app(device="cuda", api_key=None, max_pending=8):
    if device not in ("cuda", "cpu") or max_pending < 1:
        raise ValueError("Select cuda or cpu and a positive pending request limit.")

    @asynccontextmanager
    async def lifespan(app):
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        app.state.engine = PrefillEngine(device)
        app.state.gate = asyncio.Lock()
        app.state.pending = 0
        app.state.totals = {name: Totals() for name in app.state.engine.backends}
        yield

    app = FastAPI(title="Fused Attention Service", version="1.0", lifespan=lifespan)

    def authorize(provided: Annotated[str | None, Depends(API_KEY)]):
        if api_key and not secrets.compare_digest((provided or "").encode(), api_key.encode()):
            raise HTTPException(401, "A valid X-API-Key header is required.")

    @app.get("/", include_in_schema=False)
    async def home():
        return RedirectResponse("/docs")

    @app.get("/healthz")
    async def health(request: Request):
        engine = request.app.state.engine
        return {"status": "ready", "device": engine.device.type, "gpu": engine.gpu,
                "backends": engine.backends}

    @app.get("/v1/stats", dependencies=[Depends(authorize)])
    async def stats(request: Request):
        state = request.app.state
        return {"pending": state.pending, "max_pending": max_pending,
                "backends": {name: asdict(totals) for name, totals in state.totals.items()}}

    async def process(request, work, started, binary):
        state = request.app.state
        if work.backend not in state.engine.backends:
            raise HTTPException(400, "Backend unavailable on this device. See /healthz.")
        if state.pending >= max_pending:
            raise HTTPException(503, "The inference queue is full.", headers={"Retry-After": "1"})
        state.pending += 1
        try:
            try:
                payload = await asyncio.wait_for(read_tensor(request, work), timeout=10) if binary else None
            except TimeoutError as error:
                raise HTTPException(408, "Input upload timed out.") from error
            queued = time.perf_counter()
            try:
                async with state.gate:
                    queue_ms = (time.perf_counter() - queued) * 1000
                    result, compute_ms, gpu_ms = await run_in_threadpool(state.engine.infer, work, payload)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
        finally:
            state.pending -= 1
        elapsed = (time.perf_counter() - started) * 1000
        tokens = work.batch * work.tokens
        totals = state.totals[work.backend]
        totals.requests += 1
        totals.input_tokens += tokens
        totals.server_ms += elapsed
        return result, {"input_tokens": tokens, "queue_ms": queue_ms, "compute_ms": compute_ms,
                        "gpu_ms": gpu_ms, "server_ms": elapsed,
                        "server_tokens_per_second": 1000 * tokens / elapsed}

    @app.post("/v1/demo", dependencies=[Depends(authorize)])
    async def demo(request: Request, work: Annotated[Workload, Query()]):
        """Run a request with deterministic sample inputs."""
        mean, metrics = await process(request, work, time.perf_counter(), binary=False)
        return {"backend": work.backend, "shape": work.shape, "device": device,
                "output_mean": mean, **metrics}

    @app.post("/v1/prefill", dependencies=[Depends(authorize)], response_class=Response,
              openapi_extra={"requestBody": {"required": True, "content": {
                  "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
              }}})
    async def prefill(request: Request, work: Annotated[Workload, Query()]):
        """Process a little-endian contiguous FP16 tensor and return FP16 bytes."""
        output, metrics = await process(request, work, time.perf_counter(), binary=True)
        headers = {"X-Backend": work.backend, "X-Device": device,
                   "X-Output-Shape": ",".join(map(str, work.shape))}
        headers.update({f"X-{name.replace('_', '-')}": str(value)
                        for name, value in metrics.items() if value is not None})
        return Response(output, media_type="application/octet-stream", headers=headers)

    return app


async def read_tensor(request, work):
    if request.headers.get("content-type", "").split(";", 1)[0] != "application/octet-stream":
        raise HTTPException(415, "Use application/octet-stream for the FP16 tensor.")
    expected = work.batch * work.tokens * work.width * 2
    declared = request.headers.get("content-length")
    if declared is not None and declared != str(expected):
        raise HTTPException(422, f"Expected exactly {expected} input bytes.")
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > expected:
            raise HTTPException(413, f"Expected at most {expected} input bytes.")
        payload.extend(chunk)
    if len(payload) != expected:
        raise HTTPException(422, f"Expected exactly {expected} input bytes.")
    return payload


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-pending", type=int, default=8)
    args = parser.parse_args()
    key = os.environ.get("PREFILL_API_KEY")
    if args.host not in ("127.0.0.1", "::1", "localhost") and not key:
        parser.error("Set PREFILL_API_KEY before binding to a non-loopback address.")
    uvicorn.run(create_app(args.device, key, args.max_pending), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
