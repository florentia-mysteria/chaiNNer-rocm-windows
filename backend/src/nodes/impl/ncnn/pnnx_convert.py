"""
PyTorch -> NCNN through pnnx (TorchScript -> pnnx -> NCNN, no ONNX).

Used for architectures the ONNX route cannot convert. pnnx traces the model at
one input size and bakes shapes into the graph, so the result only accepts
that size; it is recorded in the Input layer, and the NCNN upscale node then
tiles images with exactly that tile size.
"""

from __future__ import annotations

import copy
import os
import subprocess
import tempfile

import torch
from spandrel import ImageModelDescriptor
from spandrel.architectures.DAT import DAT

from logger import logger

from .model import NcnnModel


def supports_pnnx(model: ImageModelDescriptor) -> bool:
    return isinstance(model.model, DAT)


def _prepare(model: ImageModelDescriptor) -> torch.nn.Module:
    net = copy.deepcopy(model.model).float().cpu().eval()
    # spandrel-rocm replaces the forward of some modules (HIP depthwise conv)
    # with a function bound to the *original* module; deepcopy keeps that
    # reference, so the copy would trace the original's weights as constants.
    # The plain PyTorch forward is what pnnx needs anyway.
    for m in net.modules():
        m.__dict__.pop("forward", None)
        m.__dict__.pop("_spandrel_dwconv_patched", None)
    net.requires_grad_(False)
    if isinstance(model.model, DAT):
        from .pnnx_dat import rewrite_dat_for_ncnn  # ruff-disable=PLC0415

        net = rewrite_dat_for_ncnn(net)
    return net


def convert_with_pnnx(
    model: ImageModelDescriptor, input_size: int, fp16: bool
) -> NcnnModel:
    """Convert `model` for inputs of exactly `input_size` x `input_size` pixels."""
    try:
        import pnnx  # ruff-disable=PLC0415
    except ImportError as e:
        raise ModuleNotFoundError(
            "Converting this architecture to NCNN requires pnnx. Please install it"
            " (it is part of the PyTorch package) through the dependency manager."
        ) from e

    in_nc = model.input_channels
    net = _prepare(model)
    x = torch.rand(1, in_nc, input_size, input_size)

    with tempfile.TemporaryDirectory(prefix="chainner-pnnx-") as tmp:
        pt = os.path.join(tmp, "model.pt")
        with torch.no_grad():
            traced = torch.jit.trace(net, x, check_trace=False)
        traced.save(pt)
        del traced, net

        outputs = ("pnnxparam", "pnnxbin", "pnnxpy", "pnnxonnx")
        outputs += ("ncnnparam", "ncnnbin", "ncnnpy")
        files = {k: os.path.join(tmp, f"model.{k}") for k in outputs}
        cmd = [
            pnnx.EXEC_PATH,
            pt,
            f"inputshape=[1,{in_nc},{input_size},{input_size}]f32",
            "device=cpu",
            f"fp16={1 if fp16 else 0}",
            *(f"{k}={v}" for k, v in files.items()),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp, check=False)
        param, bin_ = files["ncnnparam"], files["ncnnbin"]
        if proc.returncode != 0 or not (os.path.exists(param) and os.path.exists(bin_)):
            logger.error(
                "pnnx failed (%s):\n%s\n%s", proc.returncode, proc.stdout, proc.stderr
            )
            raise RuntimeError("pnnx could not convert the model to NCNN.")
        unsupported = [
            ln.split()[0]
            for ln in open(param, encoding="utf-8").read().splitlines()[2:]
            if "." in ln.split()[0]
        ]
        if unsupported:
            raise RuntimeError(
                "pnnx left layers that NCNN does not support: "
                + ", ".join(sorted(set(unsupported)))
            )

        ncnn_model = NcnnModel.load_from_file(param, bin_)

    for layer in ncnn_model.layers:
        if layer.op_type == "Input":
            layer.add_param(0, input_size)
            layer.add_param(1, input_size)
            layer.add_param(2, in_nc)
            break
    return ncnn_model
