"""
PixelFlow-10M: Ultra-Compact Text-Conditioned Pixel-Space Rectified Flow Generator.
Operates directly in 64x64 RGB pixel space (no VAE blur) with:
  - Sinusoidal timestep + CLIP text conditioning via AdaGN (scale & shift)
  - FlashAttention (PyTorch SDPA) self-attention at 16x16 and 8x8
  - Rectified Flow (Flow Matching) with Logit-Normal timestep sampling (SD3/FLUX)
  - Classifier-Free Guidance (CFG) + 2nd-order Heun ODE sampler
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float()[:, None] * freqs[None, :] * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


class AdaGNResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(16, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(min(16, out_ch), out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = ch // num_heads
        self.norm = nn.GroupNorm(min(16, ch), ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1, bias=False)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, self.head_dim, h * w)
        q, k, v = qkv.unbind(dim=1)  # (B, heads, head_dim, N)
        q = q.transpose(-2, -1)      # (B, heads, N, head_dim)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).reshape(b, c, h, w)
        return x + self.proj(out)


class PixelFlowUNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 64,
        ch_mults=(1, 2, 3, 4),
        text_dim: int = 512,
        cond_dim: int = 256,
    ):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.null_text = nn.Parameter(torch.zeros(1, text_dim))

        chs = [base_ch * m for m in ch_mults]  # [64, 128, 192, 256]
        self.in_conv = nn.Conv2d(in_ch, chs[0], 3, padding=1)

        # Encoder
        self.enc0 = nn.ModuleList([AdaGNResBlock(chs[0], chs[0], cond_dim), AdaGNResBlock(chs[0], chs[0], cond_dim)])
        self.down0 = nn.Conv2d(chs[0], chs[1], 3, stride=2, padding=1)  # 32x32

        self.enc1 = nn.ModuleList([AdaGNResBlock(chs[1], chs[1], cond_dim), AdaGNResBlock(chs[1], chs[1], cond_dim)])
        self.down1 = nn.Conv2d(chs[1], chs[2], 3, stride=2, padding=1)  # 16x16

        self.enc2 = nn.ModuleList([AdaGNResBlock(chs[2], chs[2], cond_dim), AdaGNResBlock(chs[2], chs[2], cond_dim)])
        self.attn2 = SelfAttention2d(chs[2], num_heads=4)
        self.down2 = nn.Conv2d(chs[2], chs[3], 3, stride=2, padding=1)  # 8x8

        # Bottleneck (8x8)
        self.mid1 = AdaGNResBlock(chs[3], chs[3], cond_dim)
        self.mid_attn = SelfAttention2d(chs[3], num_heads=4)
        self.mid2 = AdaGNResBlock(chs[3], chs[3], cond_dim)

        # Decoder
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(chs[3], chs[2], 3, padding=1))
        self.dec2 = nn.ModuleList([AdaGNResBlock(chs[2] * 2, chs[2], cond_dim), AdaGNResBlock(chs[2], chs[2], cond_dim)])
        self.dec_attn2 = SelfAttention2d(chs[2], num_heads=4)

        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(chs[2], chs[1], 3, padding=1))
        self.dec1 = nn.ModuleList([AdaGNResBlock(chs[1] * 2, chs[1], cond_dim), AdaGNResBlock(chs[1], chs[1], cond_dim)])

        self.up0 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(chs[1], chs[0], 3, padding=1))
        self.dec0 = nn.ModuleList([AdaGNResBlock(chs[0] * 2, chs[0], cond_dim), AdaGNResBlock(chs[0], chs[0], cond_dim)])

        self.out_norm = nn.GroupNorm(min(16, chs[0]), chs[0])
        self.out_conv = nn.Conv2d(chs[0], in_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        cond = self.time_emb(t) + self.text_proj(text_emb)

        h0 = self.in_conv(x)
        for blk in self.enc0:
            h0 = blk(h0, cond)

        h1 = self.down0(h0)
        for blk in self.enc1:
            h1 = blk(h1, cond)

        h2 = self.down1(h1)
        for blk in self.enc2:
            h2 = blk(h2, cond)
        h2 = self.attn2(h2)

        h = self.down2(h2)
        h = self.mid1(h, cond)
        h = self.mid_attn(h)
        h = self.mid2(h, cond)

        h = torch.cat([self.up2(h), h2], dim=1)
        for blk in self.dec2:
            h = blk(h, cond)
        h = self.dec_attn2(h)

        h = torch.cat([self.up1(h), h1], dim=1)
        for blk in self.dec1:
            h = blk(h, cond)

        h = torch.cat([self.up0(h), h0], dim=1)
        for blk in self.dec0:
            h = blk(h, cond)

        return self.out_conv(F.silu(self.out_norm(h)))


@torch.no_grad()
def sample_rectified_flow(
    model: PixelFlowUNet,
    text_emb: torch.Tensor,
    steps: int = 25,
    cfg_scale: float = 3.5,
    seed: int = 42,
) -> torch.Tensor:
    """2nd-order Heun ODE sampler with Classifier-Free Guidance."""
    device = text_emb.device
    n = text_emb.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n, 3, 64, 64), device=device, generator=g)
    null_emb = model.null_text.expand(n, -1).to(device)

    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)

    def velocity(xt, t_scalar):
        t_vec = torch.full((n,), t_scalar, device=device)
        if cfg_scale == 1.0:
            return model(xt, t_vec, text_emb)
        v_uncond = model(xt, t_vec, null_emb)
        v_cond = model(xt, t_vec, text_emb)
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    for i in range(steps):
        t0, t1 = ts[i].item(), ts[i + 1].item()
        dt = t1 - t0
        v0 = velocity(x, t0)
        x_euler = x + dt * v0
        if i < steps - 1:
            v1 = velocity(x_euler, t1)
            x = x + 0.5 * dt * (v0 + v1)
        else:
            x = x_euler

    return x.clamp(-1.0, 1.0)


if __name__ == "__main__":
    m = PixelFlowUNet()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"PixelFlowUNet parameters: {n_params:,} ({n_params * 2 / (1024**2):.2f} MB in fp16)")
    x = torch.randn(2, 3, 64, 64)
    t = torch.rand(2)
    c = torch.randn(2, 512)
    y = m(x, t, c)
    assert y.shape == x.shape
    out = sample_rectified_flow(m, c, steps=4, cfg_scale=2.0)
    assert out.shape == x.shape
    print("Forward + Heun CFG sampling sanity check PASSED!")
