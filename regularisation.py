"""Weight penalties and image augmentation for flattened EMNIST inputs."""
import torch
import math
import torch.nn.functional as F

AUG_MAX_DEGREES = 10.0  # rotation range: uniform in [-10, 10] degrees
AUG_MAX_SHIFT = 2.0     # offset range: uniform in [-2, 2] pixels on each axis of the sampling grid

def random_affine(inputs, max_degrees=AUG_MAX_DEGREES, max_shift=AUG_MAX_SHIFT):
    """Randomly rotate and shift each flattened 28x28 image in a batch."""
    n = inputs.shape[0]
    images = inputs.view(n, 1, 28, 28)
    angles = (2 * torch.rand(n, device=inputs.device, dtype=inputs.dtype) - 1) * math.radians(max_degrees)
    # affine_grid uses coordinates from -1 to 1 across the image, so one pixel is 2/28.
    # Each output pixel is read from the input at (rotated position + offset), so the visible
    # shift of the character is the offset rotated back (up to about 2.3 px on one axis at 10 deg).
    shifts = (2 * torch.rand(n, 2, device=inputs.device, dtype=inputs.dtype) - 1) * max_shift * 2 / 28
    cos, sin = torch.cos(angles), torch.sin(angles)
    # One 2x3 matrix [[cos, -sin, dx], [sin, cos, dy]] per image.
    theta = torch.stack([torch.stack([cos, -sin, shifts[:, 0]], dim=1),
                         torch.stack([sin, cos, shifts[:, 1]], dim=1)], dim=1)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    # Bilinear interpolation; pixels moved in from outside the image are 0 (background).
    distorted = F.grid_sample(images, grid, mode='bilinear', padding_mode='zeros',
                              align_corners=False)
    return distorted.view(n, 28 * 28)


def l1_penalty(model, l1_coeff):
    """Return lambda_1 * sum(|theta|) over all parameters."""
    return l1_coeff * sum(parameter.abs().sum() for parameter in model.parameters())

def l2_penalty(model, l2_coeff):
    """Return (lambda_2 / 2) * sum(theta^2) over all parameters."""
    # The factor 1/2 follows the L2 convention.
    return 0.5 * l2_coeff * sum(parameter.pow(2).sum() for parameter in model.parameters())

def elastic_net_penalty(model, l1_coeff, l2_coeff):
    """Return the naive elastic net penalty: L1 plus L2, without rescaling."""
    return l1_penalty(model, l1_coeff) + l2_penalty(model, l2_coeff)
