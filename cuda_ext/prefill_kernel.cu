#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

#include <cstdint>

namespace {

namespace wmma = nvcuda::wmma;
constexpr int Tile = 16;
constexpr int HeadDim = 32;
constexpr int Warps = 8;
constexpr int Threads = Warps * 32;

template <int E, int QueryTiles>
struct __align__(32) Scratch {
    constexpr static int Rows = QueryTiles * Tile;
    constexpr static int Heads = E / HeadDim;
    union {
        __half input[Tile * E];
        __half probability[QueryTiles * Heads * Tile * Tile];
    };
    __half query[Rows * E];
    __half kv[Tile * 2 * E];
    float warp_scratch[Warps][Tile * Tile];
    float context[Rows * E];
    float max_score[Heads * Rows];
    float normalizer[Heads * Rows];
    float rescale[Heads * Rows];
};

template <int E>
__device__ void load_tokens(const __half* x, __half* tile, int start, int length) {
    for (int i = threadIdx.x; i < Tile * E; i += Threads) {
        const int row = start + i / E;
        tile[i] = row < length ? x[row * E + i % E] : __float2half(0.0f);
    }
    __syncthreads();
}

// Multiply one token tile by a contiguous slice of the projection matrix.
// Each warp owns 16 output columns. Accumulate in FP32 and round once to FP16.
template <int E, int Cols, int WeightStride, bool Final>
__device__ void project(const __half* x, const __half* weights, __half* dst,
                        float (*scratch)[Tile * Tile], int active_rows) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    for (int col = warp * Tile; col < Cols; col += Warps * Tile) {
        wmma::fragment<wmma::accumulator, Tile, Tile, Tile, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < E; k += Tile) {
            wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, __half, wmma::row_major> b;
            wmma::load_matrix_sync(a, x + k, E);
            wmma::load_matrix_sync(b, weights + k * WeightStride + col, WeightStride);
            wmma::mma_sync(acc, a, b, acc);
        }
        wmma::store_matrix_sync(scratch[warp], acc, Tile, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < Tile * Tile; i += 32) {
            const int row = i / Tile;
            if (!Final || row < active_rows) {
                dst[row * Cols + col + i % Tile] = __float2half_rn(scratch[warp][i]);
            }
        }
        __syncwarp();
    }
    __syncthreads();
}

template <int E, bool Causal, int QueryTiles = 1>
__global__ void strict_prefill_kernel(const __half* x, const __half* wqkv,
                                      const __half* wo, __half* output, int n) {
    constexpr int Heads = E / HeadDim;
    constexpr int QueryRows = QueryTiles * Tile;
    constexpr float Scale = 0.1767766952966369f;  // 1/sqrt(32)
    static_assert(QueryTiles * Heads <= Warps);
    static_assert(sizeof(Scratch<E, QueryTiles>) <= 48 * 1024);
    __shared__ Scratch<E, QueryTiles> s;
    const int thread = threadIdx.x;
    const int warp = thread / 32;
    const int query_start = blockIdx.x * QueryRows;
    const int batch_offset = blockIdx.y * n * E;
    x += batch_offset;
    output += batch_offset + query_start * E;

    for (int group = 0; group < QueryTiles; ++group) {
        load_tokens<E>(x, s.input, query_start + group * Tile, n);
        project<E, E, 3 * E, false>(s.input, wqkv, s.query + group * Tile * E, s.warp_scratch, Tile);
    }
    if (thread < Heads * QueryRows) {
        s.max_score[thread] = -CUDART_INF_F;
        s.normalizer[thread] = 0.0f;
    }
    for (int i = thread; i < QueryRows * E; i += Threads) s.context[i] = 0.0f;

    // Every query group in this CTA consumes the same projected K/V tile.
    const int key_limit = Causal ? min(n, query_start + QueryRows) : n;
    for (int key_start = 0; key_start < key_limit; key_start += Tile) {
        load_tokens<E>(x, s.input, key_start, n);
        project<E, 2 * E, 3 * E, false>(s.input, wqkv + E, s.kv, s.warp_scratch, Tile);

        if (warp < QueryTiles * Heads) {
            const int group = warp / Heads;
            const int head = warp % Heads;
            wmma::fragment<wmma::accumulator, Tile, Tile, Tile, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int d = 0; d < HeadDim; d += Tile) {
                wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, __half, wmma::row_major> q;
                wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, __half, wmma::col_major> kt;
                const int col = head * HeadDim + d;
                wmma::load_matrix_sync(q, s.query + group * Tile * E + col, E);
                wmma::load_matrix_sync(kt, s.kv + col, 2 * E);
                wmma::mma_sync(acc, q, kt, acc);
            }
            wmma::store_matrix_sync(s.warp_scratch[warp], acc, Tile, wmma::mem_row_major);
        }
        __syncthreads();

        if (thread < Heads * QueryRows) {
            const int tile = thread / Tile;
            const int row_in_tile = thread % Tile;
            const int query_row = query_start + (tile / Heads) * Tile + row_in_tile;
            const int end = Causal ? min(n, query_row + 1) : n;
            auto* scores = s.warp_scratch[tile] + row_in_tile * Tile;
            float max_score = s.max_score[thread];
            for (int k = 0; k < Tile; ++k) {
                if (key_start + k < end) max_score = fmaxf(max_score, scores[k] * Scale);
            }
            const float alpha = expf(s.max_score[thread] - max_score);
            float sum = s.normalizer[thread] * alpha;
            for (int k = 0; k < Tile; ++k) {
                const float p = key_start + k < end ? expf(scores[k] * Scale - max_score) : 0.0f;
                if constexpr (QueryTiles == 1) {
                    scores[k] = p;
                } else {
                    s.probability[thread * Tile + k] = __float2half_rn(p);
                }
                sum += p;
            }
            s.max_score[thread] = max_score;
            s.normalizer[thread] = sum;
            s.rescale[thread] = alpha;
        }
        __syncthreads();

        if constexpr (QueryTiles == 1) {
            for (int i = thread; i < Tile * E; i += Threads) {
                const int channel = i % E;
                const int row = i / E;
                const int head = channel / HeadDim;
                const auto* p = s.warp_scratch[head] + row * Tile;
                float acc = s.context[i] * s.rescale[head * Tile + row];
                for (int k = 0; k < Tile; ++k) {
                    acc = fmaf(p[k], __half2float(s.kv[k * 2 * E + E + channel]), acc);
                }
                s.context[i] = acc;
            }
        } else if (warp < QueryTiles * Heads) {
            const int group = warp / Heads;
            const int head = warp % Heads;
            const int lane = thread % 32;
            wmma::fragment<wmma::matrix_a, Tile, Tile, Tile, __half, wmma::row_major> p;
            wmma::load_matrix_sync(p, s.probability + warp * Tile * Tile, Tile);
            for (int d = 0; d < HeadDim; d += Tile) {
                wmma::fragment<wmma::matrix_b, Tile, Tile, Tile, __half, wmma::row_major> v;
                wmma::fragment<wmma::accumulator, Tile, Tile, Tile, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                wmma::load_matrix_sync(v, s.kv + E + head * HeadDim + d, 2 * E);
                wmma::mma_sync(acc, p, v, acc);
                wmma::store_matrix_sync(s.warp_scratch[warp], acc, Tile, wmma::mem_row_major);
                __syncwarp();
                for (int i = lane; i < Tile * Tile; i += 32) {
                    const int row = i / Tile;
                    const int index = (group * Tile + row) * E + head * HeadDim + d + i % Tile;
                    s.context[index] = s.context[index] * s.rescale[warp * Tile + row]
                                       + s.warp_scratch[warp][i];
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    for (int group = 0; group < QueryTiles && query_start + group * Tile < n; ++group) {
        for (int i = thread; i < Tile * E; i += Threads) {
            const int head = i % E / HeadDim;
            const int row = (group * Heads + head) * Tile + i / E;
            s.input[i] = __float2half_rn(s.context[group * Tile * E + i] / s.normalizer[row]);
        }
        __syncthreads();
        project<E, E, E, true>(s.input, wo, output + group * Tile * E, s.warp_scratch,
                                min(Tile, n - query_start - group * Tile));
    }
}

template <int E, int QueryTiles = 1>
void launch(const at::Tensor& x, const at::Tensor& wqkv, const at::Tensor& wo,
            at::Tensor& output, bool causal) {
    const int n = x.size(1);
    constexpr int QueryRows = QueryTiles * Tile;
    const dim3 grid((n + QueryRows - 1) / QueryRows, x.size(0));
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const auto* xp = reinterpret_cast<const __half*>(x.const_data_ptr<at::Half>());
    const auto* qp = reinterpret_cast<const __half*>(wqkv.const_data_ptr<at::Half>());
    const auto* op = reinterpret_cast<const __half*>(wo.const_data_ptr<at::Half>());
    auto* yp = reinterpret_cast<__half*>(output.mutable_data_ptr<at::Half>());
    if (causal) {
        strict_prefill_kernel<E, true, QueryTiles><<<grid, Threads, 0, stream>>>(xp, qp, op, yp, n);
    } else {
        strict_prefill_kernel<E, false, QueryTiles><<<grid, Threads, 0, stream>>>(xp, qp, op, yp, n);
    }
}

}  // namespace

at::Tensor strict_prefill_forward(at::Tensor x, at::Tensor wqkv, at::Tensor wo, bool causal) {
    TORCH_CHECK(x.is_cuda() && x.device() == wqkv.device() && x.device() == wo.device(),
                "X, Wqkv, and Wo must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kHalf && wqkv.scalar_type() == at::kHalf &&
                wo.scalar_type() == at::kHalf, "strict prefill requires FP16 tensors");
    TORCH_CHECK(x.is_contiguous() && wqkv.is_contiguous() && wo.is_contiguous(),
                "strict prefill requires contiguous row-major tensors");
    TORCH_CHECK(x.dim() == 3 && x.size(0) >= 1 && x.size(0) <= 32 &&
                x.size(1) >= 1 && x.size(1) <= 2048, "X must be [B,N,E], B=1..32, N=1..2048");
    const auto e = x.size(2);
    TORCH_CHECK(e == 32 || e == 64 || e == 128, "strict prefill supports E in {32,64,128}");
    TORCH_CHECK(wqkv.dim() == 2 && wqkv.size(0) == e && wqkv.size(1) == 3 * e &&
                wo.dim() == 2 && wo.size(0) == e && wo.size(1) == e,
                "weights must have shapes [E,3E] and [E,E]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(wqkv.const_data_ptr()) % 32 == 0 &&
                reinterpret_cast<uintptr_t>(wo.const_data_ptr()) % 32 == 0,
                "WMMA requires weights aligned to 32 bytes");
    TORCH_CHECK(!at::globalContext().deterministicAlgorithms() ||
                !at::globalContext().deterministicFillUninitializedMemory(),
                "disable deterministic uninitialized-memory filling for the single-launch path");
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(x.get_device())->major >= 7,
                "strict prefill requires an NVIDIA GPU with compute capability 7.0 or higher");
    auto output = at::empty(x.sizes(), x.options());
    switch (e) {
        case 32: launch<32>(x, wqkv, wo, output, causal); break;
        case 64: launch<64>(x, wqkv, wo, output, causal); break;
        case 128: {
            // Keep enough CTAs for small batches to fill the SMs.
            const auto query_blocks = x.size(0) * ((x.size(1) + 31) / 32);
            if (x.size(1) > 128 && query_blocks >= 32) {
                launch<128, 2>(x, wqkv, wo, output, causal);
            } else {
                launch<128>(x, wqkv, wo, output, causal);
            }
            break;
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
