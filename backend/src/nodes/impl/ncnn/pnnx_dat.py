"""
DAT rewritten for conversion to NCNN with pnnx (batch 1, fixed input size).

NCNN tensors have at most 4 dims (pnnx also drops the batch dim), and its FP16
mode keeps intermediate values in FP16. Upstream DAT does not fit either:

- windows are built with 5-D/6-D views and qkv is split through a 5-D permute,
  which pnnx leaves as unsupported Tensor.reshape / torch.unbind layers. Here the
  window width is folded into the channel dim, (H, W, c) -> (nh, hs, nw, ws*c),
  so no step needs more than 4 dims, and qkv is sliced along channels;
- the shift-window mask is a constant per block that pnnx stores in full
  (~1 GB for a 256x256 tile). It is rebuilt from per-token region labels with
  |a - b| clamped to 1, made to depend on the input so it is not folded;
- the relative position bias is precomputed (only depends on weights);
- channel attention normalizes over all H*W pixels: the sum of squares
  overflows FP16, and pnnx maps F.normalize on this tensor to NCNN's Normalize
  layer, which normalizes the wrong axis. It is written out with a two-step
  mean of scaled squares;
- the last residual group's conv output reaches ~1.35e5 on real images, above
  FP16's 65504; it is scaled by 1/4 together with its residual, which the final
  LayerNorm makes exact.

The rewritten model computes the same function as the original (max difference
~1e-6 in FP32).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from spandrel.architectures.DAT.__arch.DAT import (
    Adaptive_Channel_Attention,
    Adaptive_Spatial_Attention,
)
from torch import nn


def _labels(mask: torch.Tensor) -> torch.Tensor:
    """
    Region label per window token (nW, N) from a shift mask (nW, N, N), as a
    plain float constant computed outside the traced graph: pnnx folds argmax's
    int64 result into a float32 attribute without converting it.
    """
    with torch.no_grad():
        lab = (mask == 0).float().argmax(-1).to(torch.float32).cpu().numpy()
    return torch.from_numpy(lab.copy()).to(mask.device)


def _mask_from_labels(lab: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
    """-100 between tokens of different regions, 0 within one; (nW, N, N)."""
    # + clamp(x, 0, 0) is 0 for any finite input, but keeps pnnx from folding
    # the mask into a constant
    lab = lab + dep.reshape(-1)[:1].clamp(0, 0)
    diff = (lab.unsqueeze(2) - lab.unsqueeze(1)).abs().clamp(max=1.0)
    return diff * -100.0


def _rel_bias(a: nn.Module) -> torch.Tensor:
    """Relative position bias (heads, N, N) of one Spatial_Attention."""
    pos = a.pos(a.rpe_biases)
    n = a.H_sp * a.W_sp
    return pos[a.relative_position_index.view(-1)].view(n, n, -1).permute(2, 0, 1)


def _win_attn(
    a: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: int,
    w: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Window attention of one Spatial_Attention on (H, W, c) tensors -> (H, W, c)."""
    hs, ws = a.H_sp, a.W_sp
    nh, nw = h // hs, w // ws
    c = q.shape[-1]
    heads = a.num_heads
    d = c // heads

    def part(t: torch.Tensor) -> torch.Tensor:  # (H, W, c) -> (nW, heads, N, d)
        t = t.reshape(nh, hs, nw, ws * c).permute(0, 2, 1, 3)
        return t.reshape(nh * nw, hs * ws, heads, d).permute(0, 2, 1, 3)

    attn = (part(q) * a.scale) @ part(k).transpose(-2, -1)  # nW, heads, N, N
    if a.position_bias:
        attn = attn + a.ncnn_rel_bias.unsqueeze(0)
    if mask is not None:
        attn = attn + mask.unsqueeze(1)
    attn = attn.softmax(dim=-1)
    x = (attn @ part(v)).permute(0, 2, 1, 3)  # nW, N, heads, d
    x = x.reshape(nh, nw, hs, ws * c).permute(0, 2, 1, 3)
    return x.reshape(h, w, c)


class _SpatialAttention(Adaptive_Spatial_Attention):
    def __init__(self, src: Adaptive_Spatial_Attention):
        nn.Module.__init__(self)
        self.__dict__.update(src.__dict__)
        for a in self.attns:
            if a.position_bias:
                with torch.no_grad():
                    a.register_buffer(
                        "ncnn_rel_bias", _rel_bias(a).detach().clone(), persistent=False
                    )

    def _shifted(self) -> bool:
        return (
            self.rg_idx % 2 == 0 and self.b_idx > 0 and (self.b_idx - 2) % 4 == 0
        ) or (self.rg_idx % 2 != 0 and self.b_idx % 4 == 0)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:  # noqa: N803
        B, L, C = x.shape  # noqa: N806
        assert B == 1, "NCNN conversion is for batch 1"
        half = C // 2
        qkv = self.qkv(x.reshape(L, C))  # 2-D: a plain Gemm in NCNN
        q, k, v = qkv[:, :C], qkv[:, C : 2 * C], qkv[:, 2 * C :]
        v_img = v.transpose(0, 1).reshape(1, C, H, W)

        split = max(self.split_size)
        pad_r = (split - W % split) % split
        pad_b = (split - H % split) % split
        ph, pw = H + pad_b, W + pad_r

        def img(t: torch.Tensor) -> torch.Tensor:
            t = t.reshape(H, W, C)
            if pad_r or pad_b:
                t = F.pad(t, (0, 0, 0, pad_r, 0, pad_b))
            return t

        q, k, v = img(q), img(k), img(v)
        a0, a1 = self.attns
        if self._shifted():
            s0, s1 = self.shift_size
            m0, m1 = self.calculate_mask(ph, pw)
            m0 = _mask_from_labels(_labels(m0.to(x.device)), x)
            m1 = _mask_from_labels(_labels(m1.to(x.device)), x)
            r0 = [torch.roll(t[..., :half], (-s0, -s1), (0, 1)) for t in (q, k, v)]
            r1 = [torch.roll(t[..., half:], (-s1, -s0), (0, 1)) for t in (q, k, v)]
            x0 = torch.roll(_win_attn(a0, *r0, ph, pw, m0), (s0, s1), (0, 1))
            x1 = torch.roll(_win_attn(a1, *r1, ph, pw, m1), (s1, s0), (0, 1))
        else:
            x0 = _win_attn(a0, q[..., :half], k[..., :half], v[..., :half], ph, pw)
            x1 = _win_attn(a1, q[..., half:], k[..., half:], v[..., half:], ph, pw)
        attened = torch.cat([x0[:H, :W], x1[:H, :W]], dim=2).reshape(1, L, C)

        conv_x = self.dwconv(v_img)  # 1, C, H, W
        channel_map = self.channel_interaction(conv_x).reshape(1, 1, C)
        spatial_map = self.spatial_interaction(
            attened.transpose(1, 2).reshape(1, C, H, W)
        )
        attened = attened * torch.sigmoid(channel_map)
        conv_x = torch.sigmoid(spatial_map) * conv_x
        conv_x = conv_x.reshape(1, C, L).transpose(1, 2)
        out = attened + conv_x
        return self.proj(out.reshape(L, C)).reshape(1, L, C)


class _ChannelAttention(Adaptive_Channel_Attention):
    def __init__(self, src: Adaptive_Channel_Attention):
        nn.Module.__init__(self)
        self.__dict__.update(src.__dict__)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:  # noqa: N803
        B, N, C = x.shape  # noqa: N806
        assert B == 1, "NCNN conversion is for batch 1"
        h = self.num_heads
        d = C // h
        qkv = self.qkv(x.reshape(N, C))

        def heads(t: torch.Tensor) -> torch.Tensor:  # N, C -> h, d, N
            return t.reshape(N, h, d).permute(1, 2, 0)

        q, k, v = heads(qkv[:, :C]), heads(qkv[:, C : 2 * C]), heads(qkv[:, 2 * C :])
        v_ = v.reshape(1, C, H, W)

        # F.normalize(t, dim=-1), FP16-safe. NCNN's Reduction sums in FP16 before
        # dividing, so the mean is taken in two steps (along each image row, then
        # over the rows) of (t / 64)^2. Rows end up with length sqrt(N) / 16, so
        # |q.k| <= N / 256; the product is scaled back by 256 / N. "+ eps" instead
        # of clamp_min, which pnnx turns into an Expression NCNN lacks.
        eps = 1e-24 / N / 4096

        def unit(t: torch.Tensor) -> torch.Tensor:
            s = t * (1 / 64)
            ms = (s * s).reshape(h, d, H, W).mean(-1).mean(-1, keepdim=True)
            return t * (torch.rsqrt(ms + eps) * (1 / 64 / 16))

        q, k = unit(q), unit(k)
        attn = (q @ k.transpose(-2, -1)) * (256.0 / N)
        attn = (attn * self.temperature).softmax(dim=-1)  # h, d, d
        attened = (attn @ v).permute(2, 0, 1).reshape(1, N, C)

        conv_x = self.dwconv(v_)
        channel_map = self.channel_interaction(
            attened.transpose(1, 2).reshape(1, C, H, W)
        )
        spatial_map = self.spatial_interaction(conv_x).reshape(1, N, 1)
        attened = attened * torch.sigmoid(spatial_map)
        conv_x = (conv_x * torch.sigmoid(channel_map)).reshape(1, C, N).transpose(1, 2)
        out = attened + conv_x
        return self.proj(out.reshape(N, C)).reshape(1, N, C)


class _ScaledLastGroup(nn.Module):
    """
    The last ResidualGroup with its output scaled by `scale` (its conv's weight
    and bias, and the residual). The model's final LayerNorm comes right after
    it and is scale-invariant, so the result is unchanged.
    """

    def __init__(self, group: nn.Module, scale: float = 0.25):
        super().__init__()
        self.group, self.scale = group, scale
        with torch.no_grad():
            group.conv.weight.mul_(scale)
            group.conv.bias.mul_(scale)

    def forward(self, x: torch.Tensor, x_size: tuple[int, int]) -> torch.Tensor:
        g = self.group
        h, w = x_size
        res = x
        for blk in g.blocks:
            x = blk(x, x_size)
        b, n, c = x.shape
        x = g.conv(x.transpose(1, 2).reshape(b, c, h, w))
        x = x.reshape(b, c, n).transpose(1, 2)
        return res * self.scale + x


def rewrite_dat_for_ncnn(net: nn.Module) -> nn.Module:
    """Rewrite a DAT model in place for pnnx; returns it."""
    net.layers[-1] = _ScaledLastGroup(net.layers[-1])
    for name, m in list(net.named_modules()):
        if type(m) is Adaptive_Spatial_Attention:
            net.set_submodule(name, _SpatialAttention(m))
        elif type(m) is Adaptive_Channel_Attention:
            net.set_submodule(name, _ChannelAttention(m))
    return net
