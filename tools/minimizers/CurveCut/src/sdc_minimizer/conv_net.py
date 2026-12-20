"""Small 1D convolutional networks in numpy: the forward pass of the conv_hazard model.

The networks were trained with PyTorch, once, before the submission
(``experiments/path8_sequence_model.py``); the image runs them with numpy only.
Each network turns a road's per-point inputs, an array ``(points, inputs)``, into
one logit per point:

1. a 1x1 convolution to ``width`` channels (the inputs' scaling is folded into it);
2. one residual block per dilation ``d``: layer norm, a convolution of ``kernel``
   taps spaced ``d`` points apart (zero padding keeps the road's length), GELU,
   a 1x1 convolution, added back to the block's input;
3. a last layer norm, GELU and a linear map to one logit.

With dilations 1, 2, 4, 8 and 16 and 5 taps, a point's logit depends on the
inputs of about 62 points behind and ahead of it.

All networks run at once, stacked on a first axis, in float32. On a 197-point road
five networks take about 8 ms and give PyTorch's logits within 1e-4.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

#: Layer norm's epsilon, as in PyTorch's ``nn.LayerNorm``.
NORM_EPSILON = 1e-5

_F = np.float32
_SQRT_HALF = _F(0.7071067811865476)


def gelu(x: NDArray[np.float32]) -> NDArray[np.float32]:
    """``x * Phi(x)``, PyTorch's exact GELU, with erf to within 1.5e-7.

    erf is Abramowitz and Stegun's formula 7.1.26 (numpy has no erf):
    ``erfc(a) = t * poly(t) * exp(-a**2)`` with ``t = 1 / (1 + 0.3275911 a)``, ``a >= 0``.
    """
    a = np.abs(x) * _SQRT_HALF
    t = 1.0 / (1.0 + _F(0.3275911) * a)
    poly = _F(1.061405429) * t
    for c in (-1.453152027, 1.421413741, -0.284496736, 0.254829592):
        poly += _F(c)
        poly *= t
    tail = 0.5 * x * poly * np.exp(-a * a)  # 0.5 * x * erfc(|x| / sqrt(2))
    return np.where(x >= 0, x - tail, tail)


def layer_norm(h: NDArray[np.float32], gamma: NDArray[np.float32], beta: NDArray[np.float32]):
    """PyTorch's ``nn.LayerNorm`` over the last axis (the channels)."""
    centred = h - h.mean(axis=-1, keepdims=True)
    variance = (centred * centred).mean(axis=-1, keepdims=True)
    return centred * (gamma / np.sqrt(variance + _F(NORM_EPSILON))) + beta


@dataclass(frozen=True)
class Block:
    """One residual block of every network; arrays are stacked over the networks."""

    dilation: int
    norm_gamma: NDArray[np.float32]  # (nets, 1, width)
    norm_beta: NDArray[np.float32]  # (nets, 1, width)
    conv: NDArray[np.float32]  # (nets, kernel, width in, width out)
    conv_bias: NDArray[np.float32]  # (nets, 1, width)
    mix: NDArray[np.float32]  # (nets, width in, width out)
    mix_bias: NDArray[np.float32]  # (nets, 1, width)


@dataclass(frozen=True)
class ConvNets:
    """Several networks of the same shape, run together; :meth:`logits` averages them."""

    inp: NDArray[np.float32]  # (inputs, nets * width): the 1x1 input layer, scaling folded in
    inp_bias: NDArray[np.float32]  # (nets * width,)
    blocks: tuple[Block, ...]
    norm_gamma: NDArray[np.float32]  # (nets, 1, width)
    norm_beta: NDArray[np.float32]  # (nets, 1, width)
    out: NDArray[np.float32]  # (nets, width, 1)
    out_bias: NDArray[np.float32]  # (nets, 1)

    @property
    def nets(self) -> int:
        """How many networks are averaged."""
        return self.out.shape[0]

    @property
    def inputs(self) -> int:
        """How many inputs each road point needs."""
        return self.inp.shape[0]

    @classmethod
    def from_arrays(
        cls, arrays: Mapping[str, NDArray[np.floating]], nets: int, dilations: Sequence[int]
    ) -> ConvNets:
        """Build the stacked networks from PyTorch's parameters.

        Args:
            arrays: For network ``k``, ``net{k}/<parameter>`` as in PyTorch's
                ``state_dict`` (``inp``, ``blocks.<b>.norm``, ``blocks.<b>.conv``,
                ``blocks.<b>.mix``, ``norm``, ``out``), and ``net{k}/mean`` and
                ``net{k}/std``, the inputs' scaling ``(x - mean) / std``.
            nets: How many networks.
            dilations: The dilation of each block, in order.
        """

        def get(name: str) -> NDArray[np.float64]:
            return np.stack([np.asarray(arrays[f"net{k}/{name}"], np.float64) for k in range(nets)])

        def channels(name: str) -> NDArray[np.float32]:  # (nets, width) -> (nets, 1, width)
            return get(name)[:, None, :].astype(_F)

        # (x - mean) / std @ W.T + b  ==  x @ (W / std).T + (b - W @ (mean / std))
        weight, mean, std = get("inp.weight")[:, :, :, 0], get("mean"), get("std")
        inp = np.concatenate([(weight[k] / std[k]).T for k in range(nets)], axis=1)
        inp_bias = np.concatenate(
            [get("inp.bias")[k] - weight[k] @ (mean[k] / std[k]) for k in range(nets)]
        )
        blocks = []
        for b, dilation in enumerate(dilations):
            p = f"blocks.{b}."
            conv = get(p + "conv.weight")  # (nets, out, in, kernel)
            blocks.append(
                Block(
                    dilation=int(dilation),
                    norm_gamma=channels(p + "norm.weight"),
                    norm_beta=channels(p + "norm.bias"),
                    conv=conv.transpose(0, 3, 2, 1).astype(_F),
                    conv_bias=channels(p + "conv.bias"),
                    mix=get(p + "mix.weight")[:, :, :, 0].transpose(0, 2, 1).astype(_F),
                    mix_bias=channels(p + "mix.bias"),
                )
            )
        return cls(
            inp=inp.astype(_F),
            inp_bias=inp_bias.astype(_F),
            blocks=tuple(blocks),
            norm_gamma=channels("norm.weight"),
            norm_beta=channels("norm.bias"),
            out=get("out.weight")[:, 0, :, None].astype(_F),
            out_bias=get("out.bias").astype(_F),
        )

    def all_logits(self, x: NDArray[np.floating]) -> NDArray[np.float32]:
        """Every network's logit at every point: ``(nets, points)``.

        Args:
            x: The road's inputs, ``(points, inputs)``, not scaled.
        """
        n = len(x)
        h = np.asarray(x, dtype=_F) @ self.inp + self.inp_bias
        h = np.ascontiguousarray(h.reshape(n, self.nets, -1).transpose(1, 0, 2))
        kernel = self.blocks[0].conv.shape[1] if self.blocks else 1
        margin = max((b.dilation * (kernel - 1) // 2 for b in self.blocks), default=0)
        padded = np.zeros((self.nets, n + 2 * margin, h.shape[2]), dtype=_F)  # zero borders
        for block in self.blocks:
            padded[:, margin : margin + n] = layer_norm(h, block.norm_gamma, block.norm_beta)
            first = margin - block.dilation * (kernel - 1) // 2
            u = block.conv_bias + padded[:, first : first + n] @ block.conv[:, 0]
            for j in range(1, kernel):
                start = first + j * block.dilation
                u = u + padded[:, start : start + n] @ block.conv[:, j]
            h = h + gelu(u) @ block.mix + block.mix_bias
        u = gelu(layer_norm(h, self.norm_gamma, self.norm_beta))
        return (u @ self.out)[:, :, 0] + self.out_bias

    def logits(self, x: NDArray[np.floating]) -> NDArray[np.float64]:
        """The networks' average logit at every point, ``(points,)``."""
        return self.all_logits(x).astype(np.float64).mean(axis=0)
