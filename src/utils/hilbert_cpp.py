"""
3D Hilbert Curve C++ 内联扩展。

使用 torch.utils.cpp_extension.load_inline 在首次调用时自动编译，
后续从 torch_extensions 缓存目录加载（无需重新编译）。

算法：Skilling (2004) "Programming the Hilbert curve"
    — 数学上严格正确的 N 维 Hilbert 曲线编码
    — 单线程 C++ 对 16^3=4096 点约 1ms，对 32^3=32768 点约 8ms

用法：
    from utils.hilbert_cpp import get_hilbert_indices_3d_cpp
    flatten_idx, unflatten_idx = get_hilbert_indices_3d_cpp(16, 16, 16, p=4)
"""

import torch
import os
import math

# ── C++ 源码（Skilling 2004）─────────────────────────────────────────────────
_HILBERT_CPP_SRC = r"""
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

/*
 * Skilling (2004) algorithm: convert (x, y, z) to Hilbert distance.
 * p  = bits per dimension  (grid side = 2^p)
 * Returns a 64-bit Hilbert distance.
 */
static uint64_t xyz_to_hilbert(int p, uint32_t x, uint32_t y, uint32_t z) {
    /* Work on a transposed bit matrix X[n] where n=3 */
    uint32_t X[3] = {x, y, z};
    uint32_t M = 1u << (p - 1), Q, P, t;
    int i;

    /* Inverse undo excess work (axes -> transpose) */
    for (Q = M; Q > 1; Q >>= 1) {
        P = Q - 1;
        /* Iterate dimensions in reverse */
        for (i = 2; i >= 0; i--) {
            if (X[i] & Q) {
                X[0] ^= P;          /* invert */
            } else {
                t = (X[0] ^ X[i]) & P;
                X[0] ^= t;
                X[i] ^= t;          /* swap with X[0] */
            }
        }
    }

    /* Gray encode */
    for (i = 1; i < 3; i++) X[i] ^= X[i - 1];
    t = 0;
    for (Q = M; Q > 1; Q >>= 1)
        if (X[2] & Q) t ^= Q - 1;   /* last dimension */
    for (i = 0; i < 3; i++) X[i] ^= t;

    /* Interleave bits of X[0], X[1], X[2] to form Hilbert distance */
    uint64_t d = 0;
    for (int b = 0; b < p; b++) {
        d |= ((uint64_t)((X[0] >> b) & 1u)) << (3 * b + 2);
        d |= ((uint64_t)((X[1] >> b) & 1u)) << (3 * b + 1);
        d |= ((uint64_t)((X[2] >> b) & 1u)) << (3 * b    );
    }
    return d;
}

/*
 * Batch version: compute Hilbert distances for all (D x H x W) grid points.
 * Returns LongTensor of shape [D*H*W] containing Hilbert distances.
 */
torch::Tensor hilbert_distances_3d(int D, int H, int W, int p) {
    int64_t N = (int64_t)D * H * W;
    auto dist = torch::empty({N}, torch::dtype(torch::kInt64).device(torch::kCPU));
    auto acc  = dist.accessor<int64_t, 1>();

    int64_t idx = 0;
    for (int z = 0; z < D; z++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                acc[idx++] = (int64_t)xyz_to_hilbert(p, (uint32_t)z, (uint32_t)y, (uint32_t)x);

    return dist;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hilbert_distances_3d", &hilbert_distances_3d,
          "Compute 3D Hilbert curve distances for a D x H x W grid (CPU)",
          py::arg("D"), py::arg("H"), py::arg("W"), py::arg("p"));
}
"""

# ── 加载/编译扩展 ────────────────────────────────────────────────────────────
_EXT = None

def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load_inline
    _EXT = load_inline(
        name='hilbert_cpp_ext',
        cpp_sources=[_HILBERT_CPP_SRC],
        functions=['hilbert_distances_3d'],
        verbose=False,
    )
    return _EXT


# ── 进程级内存缓存 ───────────────────────────────────────────────────────────
_CACHE: dict = {}


def get_hilbert_indices_3d_cpp(D: int, H: int, W: int, p: int = None):
    """
    计算 3D Hilbert Curve 的展平与还原索引（C++ 实现，首次编译约 10s，후续 <1ms）。

    Args:
        D, H, W : 空间维度（Bottleneck 分辨率，如 16 x 16 x 16）
        p       : Hilbert 阶数，满足 2^p >= max(D, H, W)。默认自动推断。

    Returns:
        flatten_idx   : LongTensor [D*H*W] — raster 顺序 → Hilbert 顺序置换
        unflatten_idx : LongTensor [D*H*W] — Hilbert 顺序 → raster 顺序（逆置换）
    """
    key = (D, H, W)
    if key in _CACHE:
        return _CACHE[key]

    if p is None:
        p = max(1, math.ceil(math.log2(max(D, H, W))))

    ext = _load_ext()
    dists = ext.hilbert_distances_3d(D, H, W, p)          # LongTensor [N]
    flatten_idx   = torch.argsort(dists).long()            # raster -> Hilbert
    unflatten_idx = torch.argsort(flatten_idx).long()      # Hilbert -> raster

    _CACHE[key] = (flatten_idx, unflatten_idx)
    return flatten_idx, unflatten_idx
