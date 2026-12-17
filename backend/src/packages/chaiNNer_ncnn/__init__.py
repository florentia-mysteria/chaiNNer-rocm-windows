from api import MB, Dependency, add_package
from logger import logger
from system import is_arm_mac, is_mac

general = "NCNN uses .bin/.param models to upscale images."
recommendation = "It is recommended for AMD users"

if is_arm_mac:
    inst_hint = general
elif is_mac:
    inst_hint = f"{general} {recommendation}."
else:
    inst_hint = (
        f"{general} {recommendation} because it supports both AMD and Nvidia GPUs."
    )


package = add_package(
    __file__,
    id="chaiNNer_ncnn",
    name="NCNN",
    description=(
        f"{general} Models can be converted from PyTorch to NCNN, which requires ONNX"
        " to be installed as well.\n\nNCNN utilizes Vulkan for GPU acceleration,"
        " meaning it supports any modern GPU. However, in some cases GPU upscaling"
        " may fail, due to NCNN on Vulkan being experimental."
    ),
    dependencies=[
        # Upstream ncnn (Tencent) with Vulkan. Unlike the ncnn-vulkan 2023.6.18
        # fork it supports the layers pnnx emits for transformer models such as
        # DAT (Gemm with constant operands, MatMul, LayerNorm, GELU, expression
        # reshapes) and Vulkan cooperative matrices.
        Dependency(
            display_name="NCNN",
            pypi_name="ncnn",
            version="1.0.20261020",
            size_estimate=12 * MB,
            import_name="ncnn",
        ),
    ],
    icon="NCNN",
    color="#ED64A6",
)

ncnn_category = package.add_category(
    name="NCNN",
    description="Nodes for using the NCNN Neural Network Framework with images.",
    icon="NCNN",
    color="#ED64A6",
    install_hint=inst_hint,
)

logger.debug("Loaded package %s", package.name)
