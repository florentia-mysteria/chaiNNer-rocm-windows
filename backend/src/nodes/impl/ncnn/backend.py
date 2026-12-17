"""
The NCNN Python module and whether it runs on the GPU.

The official `ncnn` package from PyPI is preferred: it is built with Vulkan and
has the layers that pnnx emits for transformer models (Gemm with constant
operands, MatMul, LayerNorm, GELU, expression reshapes). The older
`ncnn_vulkan` package is still used when it is the only one installed.
"""

from __future__ import annotations

try:
    from ncnn import ncnn  # type: ignore

    try:
        use_gpu: bool = ncnn.get_gpu_count() > 0
    except Exception:
        use_gpu = False
except ImportError:
    from ncnn_vulkan import ncnn

    use_gpu = True

__all__ = ["ncnn", "use_gpu"]
