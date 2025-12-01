# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

### M1 Retinal Stage
## Split into FIR Filtering (with gradient feedback)
# Patching/Tokenization/Linear Embedding Phase
# Positional Encoding Phase

"""implement FIR Filters here"""

## next steps: simplyify this implementation, expect inputs of the standard MovingMNIST. Have everything nearly nested into a class inlcuding the functions
# Have it be an FIR superclass.
# have much better labeling of each operation. make sure reflect padding and conv3d work well together. And understand the conv3D.

# ---------------------------------------------------------------------------
# Base: 1D Gaussian kernel with learnable theta
# ---------------------------------------------------------------------------


class GaussianFilter(nn.Module):
    """
    Base class for Gaussian FIR filters with a learnable standard deviation `sigma`.

    Mathematics:
        - sigma > 0 is a learnable continuous parameter
        - radius r = 2 * sigma  (rounded to int)
        - discrete support n in [-r, ..., 0, ..., +r]   (length = 2*r + 1)
        - kernel[n] ∝ exp( - n^2 / (2 * sigma^2) )
        - kernel is normalized: sum_n kernel[n] = 1

    This gives an odd-length, symmetric kernel whose width is about 4*sigma
    in discrete samples.

    filter_kind: "low" or "high"
        - "low"  -> Gaussian blur   (low-pass)
        - "high" -> x - low_pass(x) (high-pass via residual)

    constraint (optional dict):
        - "mode": "softplus" or "clamp"  (default: "softplus")
        - "max_sigma": float or None     (only for clamp)
        - "padding_mode": "reflect" | "replicate" | "constant" (default: "reflect")
        - "pad_value": float             (only for constant padding; default 0.0)
    """

    def __init__(
        self,
        sigma: float,
        learnable: bool = False,
        min_sigma: float = 1e-3,
        constraint: dict | None = None,
        filter_kind: str = "low",
    ):
        super().__init__()

        assert filter_kind in ("low", "high"), "filter_kind must be 'low' or 'high'"

        self.filter_kind = filter_kind
        self.min_sigma = float(min_sigma)
        self.constraint = constraint or {}

        sigma = float(sigma)
        if learnable:
            # sigma is a parameter that will be bounded to (min_sigma, max_sigma)
            self.sigma = nn.Parameter(torch.tensor(sigma, dtype=torch.float32))
        else:
            # register as buffer so it moves with .to(device)
            self.register_buffer(
                "sigma",
                torch.tensor(sigma, dtype=torch.float32),
                persistent=False,
            )

    # ------------------------------------------------------------------ #
    # Helper: enforce constraints on sigma
    # ------------------------------------------------------------------ #

    def _bounded_sigma(self) -> torch.Tensor:
        """
        Return sigma after applying positivity / range constraints.
        """
        raw_sigma = self.sigma
        mode = self.constraint.get("mode", "softplus")
        max_sigma = self.constraint.get("max_sigma", None)

        if mode == "softplus":
            # strictly positive; shifted by min_sigma
            sigma = F.softplus(raw_sigma) + self.min_sigma
        elif mode == "clamp":
            if max_sigma is None:
                sigma = torch.clamp(raw_sigma, min=self.min_sigma)
            else:
                sigma = torch.clamp(raw_sigma, min=self.min_sigma, max=max_sigma)
        else:
            # fallback: only enforce minimum
            sigma = torch.clamp(raw_sigma, min=self.min_sigma)

        return sigma

    # ------------------------------------------------------------------ #
    # Helper: build 1D Gaussian kernel from sigma
    # ------------------------------------------------------------------ #

    def _gaussian_kernel_1d(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, int]:
        """
        Create a normalized 1D Gaussian kernel and return (kernel, radius).

        Discrete design:
            sigma -> radius r = 2 * sigma
            indices n = [-r, ..., 0, ..., +r]  (length = 2*r + 1)

        This matches the notes:
            - radius r = 2 * sigma
            - window length ≈ 4 * sigma + 1 samples
            - symmetric FIR approximation of a continuous Gaussian.
        """

        sigma = self._bounded_sigma().to(device=device, dtype=dtype)

        # Detach for radius computation (no gradient through rounding)
        sigma_val = float(sigma.detach().cpu())
        radius = max(1, int(2.0 * sigma_val))  # r = 2 * sigma

        # Sample points n in [-r, ..., +r]
        n = torch.arange(-radius, radius + 1, device=device, dtype=dtype)

        # Gaussian formula with variance sigma^2
        kernel = torch.exp(-0.5 * (n / sigma) ** 2)

        # Normalize so sum_n kernel[n] = 1
        kernel = kernel / kernel.sum()

        return kernel, radius

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError(
            "Use GaussianSpatialFilter or GaussianTemporalFilter subclasses."
        )


# ---------------------------------------------------------------------------
# Spatial filter: operates over H, W (per frame)
# ---------------------------------------------------------------------------


class GaussianSpatialFilter(GaussianFilter):
    """
    Spatial Gaussian filter (low- or high-pass).

    Input shapes supported:
        - (B, C, H, W)          : single images
        - (B, C, T, H, W)       : video; filter applied per frame over H,W
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding_mode = self.constraint.get("padding_mode", "reflect")
        pad_value = float(self.constraint.get("pad_value", 0.0))

        # Build 1D Gaussian kernel from sigma
        kernel_1d, radius = self._gaussian_kernel_1d(x.device, x.dtype)

        # 2D separable Gaussian:
        #   first convolve horizontally with kx
        #   then convolve vertically   with ky
        kx = kernel_1d.view(1, 1, 1, -1)  # shape: (1, 1, 1, K)
        ky = kernel_1d.view(1, 1, -1, 1)  # shape: (1, 1, K, 1)

        # ------------------------------------------------------------------
        # Reshape input so we always operate on a (B_eff, C, H, W) tensor
        # ------------------------------------------------------------------
        if x.dim() == 4:
            # (B, C, H, W)
            x_reshaped = x
            is_video = False
        elif x.dim() == 5:
            # (B, C, T, H, W) -> fuse T into batch dimension
            B, C, T, H, W = x.shape
            x_reshaped = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            is_video = True
        else:
            raise ValueError(
                f"GaussianSpatialFilter expects 4D or 5D input, got shape {x.shape}"
            )

        C = x_reshaped.shape[1]

        # Same kernel for all channels -> use grouped conv
        weight_x = kx.expand(C, 1, 1, kx.size(-1))  # (C, 1, 1, K)
        weight_y = ky.expand(C, 1, ky.size(-2), 1)  # (C, 1, K, 1)

        # Pad on both spatial dimensions by `radius`
        pad2d = (radius, radius, radius, radius)  # (left, right, top, bottom)
        if padding_mode == "constant":
            x_padded = F.pad(x_reshaped, pad2d, mode=padding_mode, value=pad_value)
        else:
            x_padded = F.pad(x_reshaped, pad2d, mode=padding_mode)

        # Low-pass via separable convolution
        y_lp = F.conv2d(x_padded, weight=weight_x, groups=C)
        y_lp = F.conv2d(y_lp, weight=weight_y, groups=C)

        # Undo the (B, T) flattening if input was 5D
        if is_video:
            B, C, T, H, W = x.shape
            y_lp = y_lp.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)

        # High-pass option: identity minus low-pass
        if self.filter_kind == "low":
            return y_lp
        else:  # "high"
            return x - y_lp


# Convenience wrappers: explicit LP / HP spatial filters
class GaussianSpatialLP(GaussianSpatialFilter):
    def __init__(self, sigma, learnable=False, min_sigma=1e-3, constraint=None):
        super().__init__(
            sigma=sigma,
            learnable=learnable,
            min_sigma=min_sigma,
            constraint=constraint,
            filter_kind="low",
        )


class GaussianSpatialHP(GaussianSpatialFilter):
    def __init__(self, sigma, learnable=False, min_sigma=1e-3, constraint=None):
        super().__init__(
            sigma=sigma,
            learnable=learnable,
            min_sigma=min_sigma,
            constraint=constraint,
            filter_kind="high",
        )


# ---------------------------------------------------------------------------
# Temporal filter: operates over T (per pixel)
# ---------------------------------------------------------------------------


class GaussianTemporalFilter(GaussianFilter):
    """
    Temporal Gaussian filter (low- or high-pass).

    Input shapes supported:
        - (B, C, T)        : 1D temporal signals per channel
        - (B, C, T, H, W)  : video; filter applied along T for each (H, W)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding_mode = self.constraint.get("padding_mode", "reflect")
        pad_value = float(self.constraint.get("pad_value", 0.0))

        # Build 1D Gaussian kernel along time
        kernel_1d, radius = self._gaussian_kernel_1d(x.device, x.dtype)
        K = kernel_1d.numel()

        if x.dim() == 5:
            # (B, C, T, H, W) -> use conv3d with kernel (K,1,1)
            B, C, T, H, W = x.shape

            weight = kernel_1d.view(1, 1, K, 1, 1)  # (1,1,K,1,1)
            weight = weight.expand(C, 1, K, 1, 1)  # (C,1,K,1,1)

            # Pad only along T (front, back), spatial paddings = 0
            pad3d = (0, 0, 0, 0, radius, radius)
            if padding_mode == "constant":
                x_padded = F.pad(x, pad3d, mode=padding_mode, value=pad_value)
            else:
                x_padded = F.pad(x, pad3d, mode=padding_mode)

            y_lp = F.conv3d(x_padded, weight=weight, groups=C)

        elif x.dim() == 3:
            # (B, C, T) -> conv1d along T
            B, C, T = x.shape

            weight = kernel_1d.view(1, 1, K)  # (1,1,K)
            weight = weight.expand(C, 1, K)  # (C,1,K)

            pad1d = (radius, radius)
            if padding_mode == "constant":
                x_padded = F.pad(x, pad1d, mode=padding_mode, value=pad_value)
            else:
                x_padded = F.pad(x, pad1d, mode=padding_mode)

            y_lp = F.conv1d(x_padded, weight=weight, groups=C)

        else:
            raise ValueError(
                f"GaussianTemporalFilter expects 3D or 5D input, got shape {x.shape}"
            )

        if self.filter_kind == "low":
            return y_lp
        else:  # "high"
            return x - y_lp


class GaussianTemporalLP(GaussianTemporalFilter):
    def __init__(self, sigma, learnable=False, min_sigma=1e-3, constraint=None):
        super().__init__(
            sigma=sigma,
            learnable=learnable,
            min_sigma=min_sigma,
            constraint=constraint,
            filter_kind="low",
        )


class GaussianTemporalHP(GaussianTemporalFilter):
    def __init__(self, sigma, learnable=False, min_sigma=1e-3, constraint=None):
        super().__init__(
            sigma=sigma,
            learnable=learnable,
            min_sigma=min_sigma,
            constraint=constraint,
            filter_kind="high",
        )


"""End of FIR Filter implementation"""

"""custom class implemented for dual stream patch emebed here"""


"""end of custom implementation"""


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding
    """

    def __init__(self, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class PatchEmbed3D(nn.Module):
    """
    Image to Patch Embedding
    """

    def __init__(
        self,
        patch_size=16,
        tubelet_size=2,
        in_chans=3,
        embed_dim=768,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size

        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x, **kwargs):
        B, C, T, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x
