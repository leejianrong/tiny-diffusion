import torch
import torch.nn.functional as F

def match_spatial_dims(x, x_desired):
    """
    Resize tensor x to match the spatial dimensions of x_desired.
    
    Args:
        x (torch.Tensor): Input tensor of shape (N, C, H, W)
        x_desired (torch.Tensor): Reference tensor of shape (N, C, H_desired, W_desired)
    
    Returns:
        torch.Tensor: Resized tensor with spatial dims matching x_desired
    """
    # Use .size() consistently instead of mixing .shape and .size()
    desired_height = x_desired.size(2)
    desired_width = x_desired.size(3)
    
    current_height = x.size(2)
    current_width = x.size(3)
    
    if current_height != desired_height or current_width != desired_width:
        x = F.interpolate(
            x, 
            size=(desired_height, desired_width),
            mode='bilinear', 
            align_corners=False
        )
    return x


def orthonormalize_groupwise(w):
    """
    Enforce (approximate) orthonormality inside every 'groups' block.
    w : (out_ch, 1, kH, kW) where out_ch = groups * K
    """
    groups, K, _kH, _kW = w.shape[0] // w.groups, w.shape[0] // w.groups, *w.shape[2:]
    w_reshaped = w.view(groups, K, -1)                       # (G, K, kH*kW)
    # Gram–Schmidt lite: normalise each vector
    w_reshaped = F.normalize(w_reshaped, dim=2)
    return w_reshaped.view_as(w)


def circular_analysis(x, kernel, groups, dilation=1):
    """Undecimated analysis (stride 1) with periodic boundaries.

    Returns a map the same size as `x` for any kernel size and dilation, so no resizing is needed.
    `circular_synthesis` is its exact adjoint, which makes a tight frame a perfect-reconstruction pair.
    """
    total = (kernel.shape[-1] - 1) * dilation
    left = total // 2
    x = F.pad(x, (left, total - left, left, total - left), mode="circular")
    return F.conv2d(x, kernel, groups=groups, dilation=dilation)


def circular_synthesis(coeffs, kernel, groups, dilation=1):
    """Adjoint of `circular_analysis`: transposed conv, then wrap the border back around."""
    total = (kernel.shape[-1] - 1) * dilation
    left = total // 2
    y = F.conv_transpose2d(coeffs, kernel, groups=groups, dilation=dilation)
    h, w = coeffs.shape[-2:]
    idx_h = (torch.arange(h + total, device=y.device) - left) % h
    idx_w = (torch.arange(w + total, device=y.device) - left) % w
    rows = y.new_zeros(*y.shape[:2], h, w + total).index_add_(2, idx_h, y)
    return y.new_zeros(*y.shape[:2], h, w).index_add_(3, idx_w, rows)
