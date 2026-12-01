"""CPU contract tests and a CUDA stream integration test for dense prefill."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_prefill import ATOL, check_output, make_inputs
from prefill import naive_prefill, reference_prefill, sdpa_prefill, strict_prefill, triton_prefill


class PrefillTests(unittest.TestCase):
    def test_cpu_baselines_against_fp32(self):
        for shape in ((1, 1, 32), (2, 17, 64), (1, 33, 128)):
            for causal in (False, True):
                for seed in (0, 17):
                    with self.subTest(shape=shape, causal=causal, seed=seed):
                        args = make_inputs(shape, seed, "cpu")
                        expected = reference_prefill(*args, causal)
                        naive = naive_prefill(*args, causal)
                        for output in (naive, sdpa_prefill(*args, causal)):
                            result = check_output(output, expected, naive)
                            self.assertEqual(result["status"], "PASS", result)

    def test_uniform_attention_and_wo(self):
        x = torch.arange(3, dtype=torch.float16).view(1, 3, 1).expand(1, 3, 64).contiguous()
        wqkv = torch.zeros((64, 192), dtype=torch.float16)
        wqkv[:, 128:] = torch.eye(64, dtype=x.dtype)
        wo = 2 * torch.eye(64, dtype=x.dtype)
        expected_causal = x.clone()
        expected_full = torch.full_like(x, 2)
        for path in (naive_prefill, reference_prefill, sdpa_prefill):
            torch.testing.assert_close(path(x, wqkv, wo, True), expected_causal, check_dtype=False)
            torch.testing.assert_close(path(x, wqkv, wo), expected_full, check_dtype=False)

    def test_rejects_unsupported_inputs(self):
        x, wqkv, wo = make_inputs((1, 17, 32), 0, "cpu")
        with self.assertRaisesRegex(ValueError, "shape"):
            naive_prefill(x[0], wqkv, wo)
        with self.assertRaisesRegex(ValueError, "contiguous FP16"):
            naive_prefill(x.float(), wqkv, wo)
        with self.assertRaisesRegex(ValueError, "contiguous FP16"):
            naive_prefill(x, wqkv, wo.t())
        with self.assertRaisesRegex(ValueError, "contiguous FP16"):
            naive_prefill(x, wqkv, wo.float())
        with self.assertRaisesRegex(ValueError, "CUDA"):
            strict_prefill(x, wqkv, wo)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            triton_prefill(x, wqkv, wo)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU stream check UNVERIFIED without CUDA")
    def test_cuda_paths_on_nondefault_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            args = make_inputs((2, 33, 64), 17, "cuda")
            expected = reference_prefill(*args, True)
            for path in (strict_prefill, triton_prefill):
                with self.subTest(path=path.__name__):
                    actual = path(*args, True)
                    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=ATOL)
        stream.synchronize()


if __name__ == "__main__":
    unittest.main(verbosity=2)
