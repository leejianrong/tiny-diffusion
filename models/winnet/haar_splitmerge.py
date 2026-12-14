import torch
import torch.nn as nn
from .splitmerge_utils import circular_analysis, circular_synthesis

class HaarSplitMerge(nn.Module):
    """
    One-level 2-D orthonormal Haar wavelet transform
    – forward()  : image  →  (coarse, detail)
    – inverse()  : (coarse, detail) → image
    """
    def __init__(self):
        super().__init__()
        
    @staticmethod
    def _haar_coeffs(x):
        """
        x : (B, C, H, W)   even H, W
        returns four sub-bands, each (B, C, H/2, W/2)
        """
        # 2×2 blocks
        x00 = x[..., 0::2, 0::2]
        x01 = x[..., 0::2, 1::2]
        x10 = x[..., 1::2, 0::2]
        x11 = x[..., 1::2, 1::2]

        # Orthonormal Haar (divide by 2)
        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh

    def forward(self, x):
        """
        Returns
        coarse : (B, 3, H/2, W/2)
        detail : (B, 9, H/2, W/2)   (LH, HL, HH stacked channel-wise)
        """
        ll, lh, hl, hh = self._haar_coeffs(x)
        detail = torch.cat([lh, hl, hh], dim=1)        # 3 × 3  = 9 channels
        return ll, detail

    @staticmethod
    def inverse(coarse, detail):
        """
        Reconstruct image from sub-bands.
        coarse : (B, 3, H/2, W/2)
        detail : (B, 9, H/2, W/2)  channel order MUST match .forward()
        """
        # unpack detail
        lh, hl, hh = torch.chunk(detail, 3, dim=1)

        ll = coarse
        # invert Haar (multiply by 0.5 = divide by 2)
        x00 = (ll + lh + hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll - lh - hl + hh) * 0.5

        # interleave to original resolution
        B, C, H2, W2 = ll.shape
        H, W = H2 * 2, W2 * 2
        out = torch.empty((B, C, H, W), device=ll.device, dtype=ll.dtype)
        out[..., 0::2, 0::2] = x00
        out[..., 0::2, 1::2] = x01
        out[..., 1::2, 0::2] = x10
        out[..., 1::2, 1::2] = x11
        return out


def _haar_filters(device=None, dtype=None):
    """Return the 4 stationary Haar filters of shape (4,1,2,2)."""
    h = torch.tensor([0.5, 0.5], device=device, dtype=dtype)
    g = torch.tensor([0.5, -0.5], device=device, dtype=dtype)
    ll = torch.outer(h, h)
    lh = torch.outer(h, g)
    hl = torch.outer(g, h)
    hh = torch.outer(g, g)
    filt = torch.stack([ll, lh, hl, hh], dim=0)         # (4, 2, 2)
    return filt.unsqueeze(1)                            # (4,1,2,2)


class StationaryHaarSplitMerge(nn.Module):
    """
    One-scale redundant Haar wavelet split / merge (tight frame).

    Parameters
    ----------
    coarse_channels : int
        Number of LL channels to expose as 'coarse' (1 by default).
    in_channels : int
        Image channels (1 = gray, 3 = RGB, …).
    """

    def __init__(
        self, 
        in_channels: int = 1
    ):
        super().__init__()
        coarse_to_in_ch_ratio = 1
        self.h = coarse_to_in_ch_ratio
        self.in_ch = in_channels

        filt = _haar_filters()
        if in_channels > 1:
            filt = filt.repeat(in_channels, 1, 1, 1)    # grouped
        self.register_buffer("analysis_filters", filt)

    # ---------- analysis ----------
    def forward(self, x):
        """
        Split into (x_coarse, x_detail).

        Shapes
        ------
        x              : (B, C, H, W)
        x_coarse       : (B, h*C, H, W)
        x_detail       : (B, (4-h)*C, H, W)
        """
        B, C, H, W = x.shape
        if C != self.in_ch:
            raise ValueError(f"Expected {self.in_ch} channels, got {C}.")
        coeffs = circular_analysis(x, self.analysis_filters, self.in_ch)
        return coeffs[:, : self.h * C], coeffs[:, self.h * C :]

    # ---------- synthesis ----------
    def inverse(self, x_coarse, x_detail):
        coeffs = torch.cat([x_coarse, x_detail], dim=1)
        return circular_synthesis(coeffs, self.analysis_filters, self.in_ch)


class MultiScaleStationaryHaar(nn.Module):
    def __init__(
        self, 
        num_scales: int = 1, 
        in_channels: int = 1, 
        coarse_to_in_ch_ratio: int = 1
    ):
        super().__init__()
        assert num_scales >= 1
        self.num_scales = num_scales
        self.in_ch = in_channels
        self.h = coarse_to_in_ch_ratio

        base = _haar_filters()
        self.register_buffer("base_filters",
                             base.repeat(in_channels, 1, 1, 1))  # (4C,1,2,2)

    # ------------ analysis -------------------------------------------------
    def forward(self, x):
        B, C, H, W = x.shape
        if C != self.in_ch:
            raise ValueError(f"expected {self.in_ch} channels, got {C}")

        details = []
        current = x

        for j in range(1, self.num_scales + 1):
            d = 2 ** (j - 1)                 # dilation
            LL, LH, HL, HH = self._analysis_once(current, d)
            details.append(torch.cat([LH, HL, HH], dim=1))
            current = LL                     # recurse on LL

        coeffs = torch.cat([current] + details[::-1], dim=1)
        x_coarse, x_detail = coeffs[:, : self.h * C], coeffs[:, self.h * C :]
        return x_coarse, x_detail

    # ------------ synthesis ------------------------------------------------
    def inverse(self, x_coarse, x_detail):
        coeffs = torch.cat([x_coarse, x_detail], dim=1)
        splits = [self.in_ch] + [3 * self.in_ch] * self.num_scales
        LLs_and_details = list(torch.split(coeffs, splits, dim=1))

        current = LLs_and_details[0]         # LL^num_scales
        for j in range(self.num_scales, 0, -1):
            d = 2 ** (j - 1)
            details = LLs_and_details[self.num_scales - j + 1]
            LH, HL, HH = torch.split(details, self.in_ch, dim=1)
            current = self._synthesis_once(current, LH, HL, HH, d)

        return current

    # ------------ helpers --------------------------------------------------
    def _analysis_once(self, x, dilation):
        y = circular_analysis(x, self.base_filters, self.in_ch, dilation)
        C = self.in_ch
        return torch.split(y, C, dim=1)      # LL,LH,HL,HH

    def _synthesis_once(self, LL, LH, HL, HH, dilation):
        
        coeffs = torch.cat([LL, LH, HL, HH], dim=1)
        return circular_synthesis(coeffs, self.base_filters, self.in_ch, dilation)
