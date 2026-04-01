"""
JSCC Semantic Communication Model  –  N = {T, R}

Implements the full architecture from the paper:
  • Swin Transformer Block (STB)  – Eqs. (11)-(12)
  • DSIE module                   – Fig. 3, Eqs. (13)-(14)
  • Encoder  T                    – Eqs. (6)-(8)
  • Decoder  R                    – Eqs. (9)-(10)
  • Channel simulation            – Eq. (1), AWGN & flat fading
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

import config as cfg


# ═══════════════════════════════════════════════════════════════════════
#  Utility helpers
# ═══════════════════════════════════════════════════════════════════════

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition feature map into non-overlapping windows.
    x : (B, H, W, C)  →  (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size,
               W // window_size, window_size, C)
    windows = (x.permute(0, 1, 3, 2, 4, 5)
                .contiguous()
                .view(-1, window_size, window_size, C))
    return windows


def window_reverse(windows: torch.Tensor, window_size: int,
                   H: int, W: int) -> torch.Tensor:
    """
    Reverse window partition.
    windows : (num_windows*B, window_size, window_size, C)  →  (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size,
                     window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ═══════════════════════════════════════════════════════════════════════
#  Window Multi-Head Self-Attention  (W-MSA / SW-MSA)
# ═══════════════════════════════════════════════════════════════════════

class WindowAttention(nn.Module):
    """
    Window-based multi-head self-attention with relative position bias.
    Supports both W-MSA and SW-MSA via the shift_size mechanism in STB.
    """

    def __init__(self, dim: int, window_size: int, num_heads: int):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1),
                         num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Compute pair-wise relative position index
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(
            torch.meshgrid(coords_h, coords_w, indexing="ij")
        )  # (2, ws, ws)
        coords_flat = torch.flatten(coords, 1)  # (2, ws*ws)
        relative_coords = (coords_flat[:, :, None]
                           - coords_flat[:, None, :])  # (2, N, N)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)  # (N, N)
        self.register_buffer("relative_position_index",
                             relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        """
        x    : (num_windows*B, N, C)   where N = window_size^2
        mask : (num_windows, N, N) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads,
                                   C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(N, N, -1)
        relative_position_bias = (relative_position_bias
                                  .permute(2, 0, 1).contiguous())
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        out = self.proj(out)
        return out


# ═══════════════════════════════════════════════════════════════════════
#  Swin Transformer Block (STB)  –  Eqs. (11)-(12)
# ═══════════════════════════════════════════════════════════════════════

class SwinTransformerBlock(nn.Module):
    """
    One STB.  odd index j → W-MSA (shift_size=0);
              even index j → SW-MSA (shift_size=window_size//2).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )

    def _compute_attn_mask(self, H: int, W: int, device: torch.device):
        """Compute attention mask for SW-MSA (shifted windows)."""
        if self.shift_size == 0:
            return None

        img_mask = torch.zeros((1, H, W, 1), device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )

        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(
            -1, self.window_size * self.window_size
        )
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0)
        attn_mask = attn_mask.masked_fill(attn_mask == 0, 0.0)
        return attn_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, C, H, W)  – feature map in channel-first format.
        """
        B, C, H, W = x.shape
        x = rearrange(x, "b c h w -> b h w c")  # → (B, H, W, C)

        shortcut = x

        # Eq. (11):  F_STB = MSA(LN(F)) + F
        x_norm = self.norm1(x)

        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(
                x_norm,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2),
            )
        else:
            shifted_x = x_norm

        # Partition windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(
            -1, self.window_size * self.window_size, C
        )

        # W-MSA / SW-MSA
        attn_mask = self._compute_attn_mask(H, W, x.device)
        attn_out = self.attn(x_windows, mask=attn_mask)

        # Merge windows
        attn_out = attn_out.view(
            -1, self.window_size, self.window_size, C
        )
        shifted_x = window_reverse(attn_out, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2),
            )
        else:
            x = shifted_x

        x = shortcut + x  # Residual

        # Eq. (12):  F_STB = MLP(LN(F)) + F
        x = x + self.mlp(self.norm2(x))

        x = rearrange(x, "b h w c -> b c h w")  # → (B, C, H, W)
        return x


# ═══════════════════════════════════════════════════════════════════════
#  DSIE Module  –  Fig. 3
# ═══════════════════════════════════════════════════════════════════════

class DSIE(nn.Module):
    """
    Deep Semantic Information Extraction module.

    Structure (Fig. 3):
      1.  L STBs   (alternating W-MSA / SW-MSA)
      2.  3×3 Conv (T_cnv1_DSIE_i) + residual from input
      3.  SNR-conditioned channel attention:
            Global Avg Pool → concat γ → 1×1 Conv → ReLU
            → 1×1 Conv → Sigmoid → element-wise weighting
    """

    def __init__(
        self,
        dim: int = cfg.DIM,
        num_stb: int = cfg.NUM_STB,
        num_heads: int = cfg.NUM_HEADS,
        window_size: int = cfg.WINDOW_SIZE,
        mlp_ratio: float = cfg.MLP_RATIO,
    ):
        super().__init__()
        self.stbs = nn.ModuleList()
        for j in range(num_stb):
            # 0-indexed: j=0 → W-MSA, j=1 → SW-MSA, ...
            shift = 0 if j % 2 == 0 else window_size // 2
            self.stbs.append(
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift,
                    mlp_ratio=mlp_ratio,
                )
            )

        # T_cnv1_DSIE_i : 3×3 conv after STBs
        self.conv_after_stb = nn.Conv2d(dim, dim, 3, 1, 1)

        # SNR-conditioned channel attention (two 1×1 convs)
        # Input channels: dim + 1 (γ is spatially broadcast to 1×1)
        self.attn_conv1 = nn.Conv2d(dim + 1, dim, 1)
        self.attn_conv2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor, snr: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, dim, H, W)
        snr : (B, 1)  –  channel SNR γ in dB
        Returns : (B, dim, H, W)
        """
        residual = x  # F^(i-1)_d_hat

        # 1) L STBs
        for stb in self.stbs:
            x = stb(x)

        # 2) 3×3 Conv + residual  →  F^(i)_d_bar
        x = self.conv_after_stb(x) + residual

        # 3) SNR-conditioned channel attention
        # Global average pooling → (B, dim, 1, 1)
        gap = F.adaptive_avg_pool2d(x, 1)

        # Concatenate γ  → (B, dim+1, 1, 1)
        snr_map = snr.view(-1, 1, 1, 1)
        gap_snr = torch.cat([gap, snr_map], dim=1)

        # Two 1×1 conv layers → sigmoid → weight
        w = F.relu(self.attn_conv1(gap_snr))
        w = torch.sigmoid(self.attn_conv2(w))  # (B, dim, 1, 1)

        # Element-wise weighting
        x = x * w

        return x


# ═══════════════════════════════════════════════════════════════════════
#  Encoder  T   –  Eqs. (6)-(8)
# ═══════════════════════════════════════════════════════════════════════

class Encoder(nn.Module):
    """
    Encoder T:
      T_cnv1  → Fs (shallow features)
      M DSIEs + T_cnv2 → Fd (deep features)
      Fusion: (Fs + Fd) ⊗ σ(FC3(FC2(FC1(GAP(Fs+Fd), γ)))) → x
    """

    def __init__(
        self,
        in_channels: int = cfg.C_IMG,
        dim: int = cfg.DIM,
        num_dsie: int = cfg.M,
        compression_ratio: float = cfg.R,
        img_size: int = cfg.IMG_SIZE,
    ):
        super().__init__()
        self.dim = dim
        self.compression_ratio = compression_ratio
        self.img_size = img_size
        self.in_channels = in_channels
        self.latent_size = max(4, img_size // 32)

        # Number of complex symbols:  k = R * H * W * C
        # We transmit 2k real values (real + imag parts)
        self.k = int(compression_ratio * img_size * img_size * in_channels)
        self.k_real = self.k * 2

        # T_cnv1 : shallow feature extraction  Eq. (6)
        self.conv_shallow = nn.Conv2d(in_channels, dim, 3, 1, 1)

        # M DSIE modules
        self.dsie_modules = nn.ModuleList([
            DSIE(dim=dim) for _ in range(num_dsie)
        ])

        # T_cnv2 : enhance deep semantic info  Eq. (7)
        self.conv_deep = nn.Conv2d(dim, dim, 3, 1, 1)

        # Fusion FC layers  Eq. (8)
        # Input: dim (from GAP) + 1 (γ)
        self.fc1 = nn.Linear(dim + 1, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.fc3 = nn.Linear(dim, dim)

        # Project a compact latent grid → k complex symbols (2k reals)
        self.to_channel = nn.Linear(
            dim * self.latent_size * self.latent_size,
            self.k_real,
        )

    def forward(self, img: torch.Tensor, snr: torch.Tensor) -> torch.Tensor:
        """
        img : (B, C, H, W)   H=W=img_size
        snr : (B, 1)         channel SNR γ (dB)
        Returns x : (B, 2k)  – power-normalized channel input
        """
        B = img.size(0)

        # Eq. (6): Fs = T_cnv1(I)
        Fs = self.conv_shallow(img)  # (B, dim, H, W)

        # Eq. (7): Fd = T_cnv2(DSIE_M(... DSIE_1(Fs, γ) ..., γ))
        Fd = Fs
        for dsie in self.dsie_modules:
            Fd = dsie(Fd, snr)
        Fd = self.conv_deep(Fd)  # (B, dim, H, W)

        # Eq. (8): Fusion
        fused = Fs + Fd  # (B, dim, H, W)

        # Global average pooling
        gap = F.adaptive_avg_pool2d(fused, 1).view(B, -1)  # (B, dim)

        # Concatenate γ
        gap_snr = torch.cat([gap, snr], dim=1)  # (B, dim+1)

        # FC layers → sigmoid → weighting factor
        w = F.relu(self.fc1(gap_snr))
        w = F.relu(self.fc2(w))
        w = torch.sigmoid(self.fc3(w))  # (B, dim)

        # Element-wise weighting  (Fs+Fd) ⊗ weight
        x = fused * w.unsqueeze(-1).unsqueeze(-1)  # (B, dim, H, W)

        # Compress the spatial map before the dense channel projection.
        x = F.adaptive_avg_pool2d(x, (self.latent_size, self.latent_size))
        x = x.view(B, -1)                # (B, dim*latent*latent)
        x = self.to_channel(x)           # (B, 2k)

        # Power normalization:  E[|x|^2] = 1  per sample
        x = (x * math.sqrt(self.k_real)
             / (torch.norm(x, dim=1, keepdim=True) + 1e-8))

        return x


# ═══════════════════════════════════════════════════════════════════════
#  Channel Simulation  –  Eq. (1)
# ═══════════════════════════════════════════════════════════════════════

class Channel(nn.Module):
    """
    Simulate AWGN or flat-fading channel.

    AWGN   :  y = x + z
    Fading :  y = h·x + z       (with perfect CSI equalisation)
    """

    def __init__(self, channel_type: str = cfg.CHANNEL_TYPE):
        super().__init__()
        self.channel_type = channel_type.lower()

    def forward(self, x: torch.Tensor,
                snr_db: torch.Tensor) -> torch.Tensor:
        """
        x      : (B, 2k) – power-normalized transmit signal
        snr_db : (B, 1)  – per-sample SNR in dB
        Returns y : (B, 2k)
        """
        B, D = x.shape

        # Convert SNR dB → linear
        snr_lin = 10.0 ** (snr_db / 10.0)  # (B, 1)

        if self.channel_type == "awgn":
            # σ²_n = P / snr_lin;  P = 1 (after power normalisation)
            sigma_n = (1.0 / (snr_lin + 1e-10)).sqrt()
            noise = sigma_n * torch.randn_like(x)
            y = x + noise

        elif self.channel_type == "fading":
            # h ~ CN(0,1)  →  Re,Im each ~ N(0, 0.5)
            h_real = torch.randn(B, 1, device=x.device) * math.sqrt(0.5)
            h_imag = torch.randn(B, 1, device=x.device) * math.sqrt(0.5)

            # |h|^2
            h_pow = h_real ** 2 + h_imag ** 2  # (B, 1)

            # σ²_n = |h|^2 / snr_lin   (P=1)
            sigma_n = (h_pow / (snr_lin + 1e-10)).sqrt()

            # Complex multiplication:  h·x  (per complex pair)
            x_re = x[:, 0::2]  # (B, k)
            x_im = x[:, 1::2]  # (B, k)
            hx_re = h_real * x_re - h_imag * x_im
            hx_im = h_real * x_im + h_imag * x_re
            hx = torch.stack([hx_re, hx_im], dim=2).view(B, D)

            noise = sigma_n * torch.randn_like(x)
            y = hx + noise

            # Perfect CSI equalisation:  y / h
            conj_re =  h_real / (h_pow + 1e-10)
            conj_im = -h_imag / (h_pow + 1e-10)
            y_re = y[:, 0::2]
            y_im = y[:, 1::2]
            eq_re = conj_re * y_re - conj_im * y_im
            eq_im = conj_re * y_im + conj_im * y_re
            y = torch.stack([eq_re, eq_im], dim=2).view(B, D)
        else:
            raise ValueError(f"Unknown channel type: {self.channel_type}")

        return y


# ═══════════════════════════════════════════════════════════════════════
#  Decoder  R   –  Eqs. (9)-(10)
# ═══════════════════════════════════════════════════════════════════════

class Decoder(nn.Module):
    """
    Decoder R:
      FC projection → feature map → SNR-conditioned enhancement
      R_cnv1 (3×3)  →  R_cnv2 (sub-pixel conv / PixelShuffle)
      →  R_cnv3 (3×3) → Î
    """

    def __init__(
        self,
        out_channels: int = cfg.C_IMG,
        dim: int = cfg.DIM,
        compression_ratio: float = cfg.R,
        img_size: int = cfg.IMG_SIZE,
        tau: int = cfg.TAU,
    ):
        super().__init__()
        self.dim = dim
        self.img_size = img_size
        self.out_channels = out_channels
        self.tau = tau
        self.latent_size = max(4, img_size // 32)

        k = int(compression_ratio * img_size * img_size * out_channels)
        self.k_real = k * 2

        # Decode channel symbols back to a compact latent grid.
        self.from_channel = nn.Linear(
            self.k_real,
            dim * self.latent_size * self.latent_size,
        )

        # Eq. (9): SNR-conditioned enhancement  (3 FC layers)
        self.fc1 = nn.Linear(dim + 1, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.fc3 = nn.Linear(dim, dim)

        # R_cnv1 : 3×3 conv – reduce / refine features  Eq. (10)
        self.conv1 = nn.Conv2d(dim, dim, 3, 1, 1)

        # R_cnv2 : sub-pixel conv for ×τ upsampling
        if tau > 1:
            self.conv_upsample = nn.Sequential(
                nn.Conv2d(dim, dim * (tau ** 2), 3, 1, 1),
                nn.PixelShuffle(tau),
            )
        else:
            self.conv_upsample = nn.Conv2d(dim, dim, 3, 1, 1)

        # R_cnv3 : 3×3 conv – map to RGB
        self.conv_out = nn.Conv2d(dim, out_channels, 3, 1, 1)

    def forward(self, y: torch.Tensor,
                snr: torch.Tensor) -> torch.Tensor:
        """
        y   : (B, 2k)   – received channel output
        snr : (B, 1)     – channel SNR γ (dB)
        Returns Î : (B, C, τH, τW)
        """
        B = y.size(0)

        # Project back to a compact feature map, then upsample to working size.
        feat = self.from_channel(y)  # (B, dim*latent*latent)
        feat = feat.view(B, self.dim, self.latent_size, self.latent_size)
        if self.latent_size != self.img_size:
            feat = F.interpolate(
                feat,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )

        # Eq. (9): SNR-conditioned enhancement
        gap = F.adaptive_avg_pool2d(feat, 1).view(B, -1)  # (B, dim)
        gap_snr = torch.cat([gap, snr], dim=1)             # (B, dim+1)

        w = F.relu(self.fc1(gap_snr))
        w = F.relu(self.fc2(w))
        w = torch.sigmoid(self.fc3(w))  # (B, dim)

        feat = feat * w.unsqueeze(-1).unsqueeze(-1)  # ŷ = y ⊗ weight

        # Eq. (10): Convolutional reconstruction
        feat = F.relu(self.conv1(feat))            # R_cnv1
        feat = F.relu(self.conv_upsample(feat))    # R_cnv2 (PixelShuffle)
        out = torch.sigmoid(self.conv_out(feat))   # R_cnv3 → [0, 1]

        return out


# ═══════════════════════════════════════════════════════════════════════
#  Full JSCC Model   N = {T, R}
# ═══════════════════════════════════════════════════════════════════════

class JSCCModel(nn.Module):
    """
    End-to-end Joint Source-Channel Coding model.
    Combines encoder T, wireless channel, and decoder R.
    """

    def __init__(
        self,
        in_channels: int = cfg.C_IMG,
        dim: int = cfg.DIM,
        num_dsie: int = cfg.M,
        compression_ratio: float = cfg.R,
        img_size: int = cfg.IMG_SIZE,
        tau: int = cfg.TAU,
        channel_type: str = cfg.CHANNEL_TYPE,
    ):
        super().__init__()
        self.encoder = Encoder(
            in_channels=in_channels,
            dim=dim,
            num_dsie=num_dsie,
            compression_ratio=compression_ratio,
            img_size=img_size,
        )
        self.channel = Channel(channel_type=channel_type)
        self.decoder = Decoder(
            out_channels=in_channels,
            dim=dim,
            compression_ratio=compression_ratio,
            img_size=img_size,
            tau=tau,
        )

    def forward(
        self,
        img: torch.Tensor,
        snr_db: torch.Tensor,
    ) -> torch.Tensor:
        """
        img    : (B, C, H, W)
        snr_db : (B, 1)
        Returns Î : (B, C, τH, τW)
        """
        x = self.encoder(img, snr_db)        # (B, 2k)
        y = self.channel(x, snr_db)          # (B, 2k)
        img_hat = self.decoder(y, snr_db)    # (B, C, τH, τW)
        return img_hat


# ═══════════════════════════════════════════════════════════════════════
#  Quick sanity check
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = JSCCModel().to(device)

    B = 2
    img = torch.rand(B, cfg.C_IMG, cfg.IMG_SIZE, cfg.IMG_sSIZE, device=device)
    snr = torch.rand(B, 1, device=device) * 12  # [0, 12] dB

    out = model(img, snr)
    print(f"Input  shape : {img.shape}")
    print(f"Output shape : {out.shape}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total params : {n_params:,}")
