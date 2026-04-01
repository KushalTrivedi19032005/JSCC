"""
Evaluation metrics for the JSCC model:
  - PSNR  (Eq. 3)
  - SSIM  (Eq. 4, via pytorch-msssim)
  - LPIPS (Eq. 5, via lpips library)
"""

import torch
import lpips as lpips_lib
from pytorch_msssim import ssim as _ssim_fn


# ────────────────────────── PSNR ───────────────────────────────────────
def calc_psnr(
    img_hr: torch.Tensor,
    img_hat: torch.Tensor,
    max_val: float = 1.0,
) -> torch.Tensor:
    """
    Peak Signal-to-Noise Ratio (dB).  Eq. (3)
    Inputs are (B, C, H, W) float tensors in [0, 1].
    Returns a scalar tensor (mean over batch).
    """
    mse = torch.mean((img_hr - img_hat) ** 2, dim=[1, 2, 3])
    psnr = 10.0 * torch.log10(max_val ** 2 / (mse + 1e-10))
    return psnr.mean()


# ────────────────────────── SSIM ───────────────────────────────────────
def calc_ssim(
    img_hr: torch.Tensor,
    img_hat: torch.Tensor,
) -> torch.Tensor:
    """
    Structural Similarity Index Measure.  Eq. (4)
    Inputs are (B, C, H, W) float tensors in [0, 1].
    Returns a scalar tensor (mean over batch).
    """
    return _ssim_fn(img_hr, img_hat, data_range=1.0, size_average=True)


# ────────────────────────── LPIPS ──────────────────────────────────────
class LPIPSMetric:
    """
    Learned Perceptual Image Patch Similarity.  Eq. (5)
    Wraps the `lpips` library (AlexNet backbone by default).
    """

    def __init__(self, net: str = "alex", device: str = "cpu"):
        self.fn = lpips_lib.LPIPS(net=net, verbose=False).to(device)
        self.fn.eval()
        for p in self.fn.parameters():
            p.requires_grad = False

    def to(self, device):
        self.fn = self.fn.to(device)
        return self

    @torch.no_grad()
    def __call__(
        self,
        img_hr: torch.Tensor,
        img_hat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Inputs are (B, C, H, W) float tensors in [0, 1].
        LPIPS expects inputs in [-1, 1], so we rescale internally.
        Returns a scalar tensor (mean over batch).
        """
        # Rescale [0,1] → [-1,1]
        a = img_hr * 2.0 - 1.0
        b = img_hat * 2.0 - 1.0
        return self.fn(a, b).mean()
