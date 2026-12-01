"""Measure client latency and aggregate prefill throughput over HTTP."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def summarize(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "p99": ordered[math.ceil(len(ordered) * 0.99) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="service base URL")
    parser.add_argument("--backend", choices=("strict", "triton", "naive", "sdpa"), default="strict")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--width", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--full-attention", action="store_true")
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--tensor", type=Path, help="optional raw FP16 input file")
    parser.add_argument("--output", type=Path, default=Path("service-traffic.json"))
    args = parser.parse_args()
    if not (1 <= args.batch <= 8 and 1 <= args.tokens <= 1024):
        parser.error("Use a batch size of 1–8 and sequence length of 1–1024.")
    if not (args.requests > 0 and args.concurrency > 0 and args.warmups >= 0):
        parser.error("Use positive request and concurrency counts and nonnegative warmups.")

    workload = dict(backend=args.backend, batch=args.batch, tokens=args.tokens,
                    width=args.width, causal=not args.full_attention)
    binary = args.tensor is not None
    body = args.tensor.read_bytes() if binary else b""
    if binary and len(body) != 2 * args.batch * args.tokens * args.width:
        parser.error("Tensor size does not match the workload shape.")
    url = f"{args.url.rstrip('/')}/v1/{'prefill' if binary else 'demo'}?{urlencode(workload)}"
    headers = {"Content-Type": "application/octet-stream"} if binary else {}
    if key := os.environ.get("PREFILL_API_KEY"):
        headers["X-API-Key"] = key

    def send(index):
        started = time.perf_counter()
        try:
            with urlopen(Request(url, data=body, headers=headers), timeout=60) as reply:
                data = reply.read()
                latency = (time.perf_counter() - started) * 1000
                if binary:
                    if len(data) != len(body):
                        raise ValueError("Invalid output size")
                    metrics = {
                        key: float(reply.headers["X-" + key.replace("_", "-")])
                        for key in ("server_ms", "gpu_ms", "queue_ms", "input_tokens")
                        if "X-" + key.replace("_", "-") in reply.headers
                    }
                    backend, device = reply.headers["X-Backend"], reply.headers["X-Device"]
                else:
                    metrics = json.loads(data)
                    backend, device = metrics["backend"], metrics["device"]
                if backend != args.backend or metrics["input_tokens"] != args.batch * args.tokens:
                    raise ValueError("Response does not match the requested workload")
                return {"index": index, "status": 200, "http_ms": latency, "device": device,
                        **{key: metrics.get(key) for key in
                           ("server_ms", "gpu_ms", "queue_ms", "input_tokens")}}
        except HTTPError as error:
            error.close()
            status = error.code
        except (URLError, OSError, ValueError, KeyError):
            status = "request_failed"
        return {"index": index, "status": status, "http_ms": (time.perf_counter() - started) * 1000}

    warmups = [send(index) for index in range(args.warmups)]
    started_at = datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        start = time.perf_counter()
        samples = list(pool.map(send, range(args.requests)))
        seconds = time.perf_counter() - start
    successes = [row for row in samples if row["status"] == 200]
    rows = {
        "url": args.url,
        "started_at": started_at,
        "workload": workload,
        "input": "caller_tensor" if binary else "deterministic_demo",
        "concurrency": args.concurrency,
        "successes": len(successes),
        "status_counts": dict(Counter(str(row["status"]) for row in samples)),
        "total_seconds": seconds,
        "aggregate_input_tokens_per_second": sum(row["input_tokens"] for row in successes) / seconds,
        "latency_ms": {
            key: summarize([row[key] for row in successes if row[key] is not None])
            for key in ("http_ms", "server_ms", "gpu_ms", "queue_ms")
        },
        "warmups": warmups,
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in rows.items()
                      if key not in ("samples", "warmups")}, indent=2))
    return int(len(successes) != args.requests or any(row["status"] != 200 for row in warmups))


if __name__ == "__main__":
    raise SystemExit(main())
