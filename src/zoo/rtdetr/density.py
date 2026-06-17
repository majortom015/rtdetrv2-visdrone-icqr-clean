"""Density priors for density-supervised query training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DensityPriorHead(nn.Module):
    """Lightweight density prediction head on the highest-resolution tokens."""

    def __init__(self, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
            nn.Softplus(),
        )
        nn.init.constant_(self.net[2].weight, 0.0)
        nn.init.constant_(self.net[2].bias, -6.0)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def build_density_targets(targets, out_hw, sigma_ratio=0.5):
    """Build box-size-aware Gaussian density maps from normalized cxcywh boxes."""
    h, w = out_hw
    device = targets[0]["boxes"].device
    dtype = targets[0]["boxes"].dtype
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    density_maps = []

    for target in targets:
        density = torch.zeros((h, w), device=device, dtype=dtype)
        boxes = target["boxes"]

        for box in boxes:
            cx, cy, bw, bh = box.unbind()
            center_x = cx.clamp(0, 1) * (w - 1)
            center_y = cy.clamp(0, 1) * (h - 1)
            sigma_x = torch.clamp(bw * w * sigma_ratio, min=1.0)
            sigma_y = torch.clamp(bh * h * sigma_ratio, min=1.0)
            gaussian = torch.exp(
                -(
                    (xx - center_x).pow(2) / (2 * sigma_x.pow(2))
                    + (yy - center_y).pow(2) / (2 * sigma_y.pow(2))
                )
            )
            gaussian = gaussian / gaussian.sum().clamp(min=1e-6)
            density = density + gaussian

        density_maps.append(density)

    return torch.stack(density_maps, dim=0).unsqueeze(1)


@torch.no_grad()
def sample_density_at_targets(targets, density_targets):
    """Sample local density values at GT centers for density-conditioned DN."""
    _, _, h, w = density_targets.shape
    weights = []

    for batch_idx, target in enumerate(targets):
        boxes = target["boxes"]
        if boxes.numel() == 0:
            weights.append(boxes.new_zeros((0,)))
            continue

        centers = boxes[:, :2].clone()
        centers[:, 0] = centers[:, 0].clamp(0, 1) * 2 - 1
        centers[:, 1] = centers[:, 1].clamp(0, 1) * 2 - 1
        grid = centers.view(1, -1, 1, 2)
        sampled = F.grid_sample(
            density_targets[batch_idx:batch_idx + 1],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).view(-1)
        weights.append(sampled)

    return weights
