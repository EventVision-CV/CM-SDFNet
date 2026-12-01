"""CM-SDFNet architecture with CGEFM, SADBCT and reconstruction modules."""

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange


class CGEFM(nn.Module):

    def __init__(self, count_ch=6, event_ch=32, out_ch=32):
        """Initialize CGEFM and its configuration."""
        super().__init__()
        self.count_branch = nn.Sequential(
            nn.Conv2d(count_ch, event_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(event_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(event_ch * 2, event_ch, kernel_size=1, bias=True), nn.Sigmoid()
        )
        if event_ch != out_ch:
            self.output_proj = nn.Conv2d(event_ch, out_ch, kernel_size=1, bias=False)
        else:
            self.output_proj = nn.Identity()
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, F_count, F_event):
        """Inject gated count features into the encoded polarity representation."""
        count_feat = self.count_branch(F_count)
        fusion_input = torch.cat([F_event, count_feat], dim=1)
        gate = self.fusion_gate(fusion_input)
        F_refined = F_event + self.alpha * gate * count_feat
        F_refined = self.output_proj(F_refined)
        return F_refined


def to_3d(x):
    """Perform to 3d."""
    return rearrange(x, "b c h w -> b (h w) c")


def to_4d(x, h, w):
    """Perform to 4d."""
    return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)


class LayerNorm4d(nn.Module):

    def __init__(self, dim):
        """Initialize LayerNorm4d and its configuration."""
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """Apply the LayerNorm4d feature transformation."""
        h, w = x.shape[-2:]
        x = to_3d(x)
        x = self.norm(x)
        return to_4d(x, h, w)


class CrossTransposedAttention(nn.Module):

    def __init__(self, dim, num_heads, bias=False):
        """Initialize CrossTransposedAttention and its configuration."""
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.k = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.v = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x_img, x_evt):
        """Compute image-query and event-key/value attention over spatial positions."""
        b, c, h, w = x_img.shape
        q = rearrange(
            self.q(x_img), "b (head c) h w -> b head c (h w)", head=self.num_heads
        )
        k = rearrange(
            self.k(x_evt), "b (head c) h w -> b head c (h w)", head=self.num_heads
        )
        v = rearrange(
            self.v(x_evt), "b (head c) h w -> b head c (h w)", head=self.num_heads
        )
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn = q @ k.transpose(-2, -1) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = rearrange(
            out, "b head c (h w) -> b (head c) h w", head=self.num_heads, h=h, w=w
        )
        return self.project_out(out)


class Mlp(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None):
        """Initialize Mlp and its configuration."""
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 2
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        """Apply the Mlp feature transformation."""
        return self.fc2(self.act(self.fc1(x)))


class SADBCT(nn.Module):

    def __init__(self, dim, num_heads, ffn_expansion_factor=2, bias=False):
        """Initialize SADBCT and its configuration."""
        super().__init__()
        self.norm1_img = LayerNorm4d(dim)
        self.norm1_evt = LayerNorm4d(dim)
        self.spatial_modulator = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim, dim * 2, kernel_size=1),
        )
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.channel_attn = CrossTransposedAttention(dim, num_heads, bias)
        self.gate_conv = nn.Sequential(
            nn.Conv2d(dim * 2, 2, kernel_size=3, padding=1), nn.Softmax(dim=1)
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = Mlp(in_features=dim, hidden_features=int(dim * ffn_expansion_factor))

    def forward(self, x_img, x_evt):
        """Adaptively fuse event-guided spatial modulation and global channel attention."""
        img_n = self.norm1_img(x_img)
        evt_n = self.norm1_evt(x_evt)
        style = self.spatial_modulator(evt_n)
        gamma, beta = style.chunk(2, dim=1)
        out_spatial = self.dwconv(img_n)
        out_spatial = (1 + gamma) * out_spatial + beta
        out_global = self.channel_attn(img_n, evt_n)
        gates = self.gate_conv(torch.cat([out_spatial, out_global], dim=1))
        gate_s, gate_g = gates.chunk(2, dim=1)
        fused = x_img + gate_s * out_spatial + gate_g * out_global
        h, w = fused.shape[-2:]
        fused_flat = to_3d(fused)
        fused_flat = fused_flat + self.ffn(self.norm2(fused_flat))
        return to_4d(fused_flat, h, w)


class ResBlock(nn.Module):

    def __init__(self, channels):
        """Initialize ResBlock and its configuration."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        """Apply the ResBlock feature transformation."""
        return x + self.body(x)


class DenseDilatedResBlock(nn.Module):

    def __init__(self, channels, dilation=2):
        """Initialize DenseDilatedResBlock and its configuration."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        """Apply the DenseDilatedResBlock feature transformation."""
        return x + self.body(x)


class EfficientShallowBlock(nn.Module):

    def __init__(self, channels):
        """Initialize EfficientShallowBlock and its configuration."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=5,
                padding=2,
                groups=channels,
                bias=False,
            ),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        """Apply the EfficientShallowBlock feature transformation."""
        return x + self.body(x)


class ReconstructionModule(nn.Module):

    def __init__(self, feat_channels=48, hidden_ratio=0.8):
        """Initialize ReconstructionModule and its configuration."""
        super().__init__()
        hidden_channels = max(16, int(round(feat_channels * hidden_ratio / 8.0)) * 8)
        self.feat_channels = feat_channels
        self.hidden_channels = hidden_channels
        self.shallow_restore = nn.Sequential(
            EfficientShallowBlock(feat_channels), EfficientShallowBlock(feat_channels)
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(
                feat_channels,
                feat_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=feat_channels,
                bias=False,
            ),
            nn.Conv2d(feat_channels, hidden_channels, kernel_size=1, bias=False),
        )
        self.refine = nn.Sequential(
            ResBlock(hidden_channels),
            ResBlock(hidden_channels),
            ResBlock(hidden_channels),
            ResBlock(hidden_channels),
            DenseDilatedResBlock(hidden_channels, dilation=2),
            DenseDilatedResBlock(hidden_channels, dilation=3),
        )
        self.align = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.Conv2d(hidden_channels, feat_channels, kernel_size=1, bias=False),
        )

    def forward(self, fused_feat):
        """Combine shallow restoration with deep residual refinement."""
        x = fused_feat
        feat_light = self.shallow_restore(x)
        z0 = self.downsample(x)
        z = self.refine(z0)
        deep_residual = z - z0
        deep_residual = F.interpolate(
            deep_residual, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        deep_residual = self.align(deep_residual)
        refined_feat = feat_light + deep_residual
        return refined_feat


class ResidualBlock(nn.Module):

    def __init__(self, channels):
        """Initialize ResidualBlock and its configuration."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        """Apply the ResidualBlock feature transformation."""
        return x + self.net(x)


class Downsample(nn.Module):

    def __init__(self, in_channels, out_channels):
        """Initialize Downsample and its configuration."""
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=4, stride=2, padding=1
        )

    def forward(self, x):
        """Apply the Downsample feature transformation."""
        return self.conv(x)


class Upsample(nn.Module):

    def __init__(self, in_channels, out_channels):
        """Initialize Upsample and its configuration."""
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x):
        """Apply the Upsample feature transformation."""
        return self.up(x)


class CMSDFNet(nn.Module):

    def __init__(self, img_ch=3, event_ch=6, base_ch=48):
        """Initialize CMSDFNet and its configuration."""
        super().__init__()
        self.init_evt = nn.Sequential(
            nn.Conv2d(event_ch, base_ch, 3, padding=1), ResidualBlock(base_ch)
        )
        self.init_img = nn.Sequential(
            nn.Conv2d(img_ch, base_ch, 3, padding=1), ResidualBlock(base_ch)
        )
        self.cgefm_l1 = CGEFM(count_ch=6, event_ch=base_ch, out_ch=base_ch)
        self.sadbct_l1 = SADBCT(dim=base_ch, num_heads=4)
        self.down_evt_l1 = Downsample(base_ch, base_ch * 2)
        self.down_img_l1 = Downsample(base_ch, base_ch * 2)
        self.res_evt_l2 = ResidualBlock(base_ch * 2)
        self.res_img_l2 = ResidualBlock(base_ch * 2)
        self.cgefm_l2 = CGEFM(count_ch=6, event_ch=base_ch * 2, out_ch=base_ch * 2)
        self.sadbct_l2 = SADBCT(dim=base_ch * 2, num_heads=8)
        self.down_evt_l2 = Downsample(base_ch * 2, base_ch * 4)
        self.down_img_l2 = Downsample(base_ch * 2, base_ch * 4)
        self.res_evt_l3 = ResidualBlock(base_ch * 4)
        self.res_img_l3 = ResidualBlock(base_ch * 4)
        self.cgefm_l3 = CGEFM(count_ch=6, event_ch=base_ch * 4, out_ch=base_ch * 4)
        self.sadbct_l3 = SADBCT(dim=base_ch * 4, num_heads=8)
        self.up_l3 = Upsample(base_ch * 4, base_ch * 2)
        self.reconstruction_l2 = ReconstructionModule(feat_channels=base_ch * 4)
        self.dec_reduce_l2 = nn.Conv2d(base_ch * 4, base_ch * 2, 1)
        self.up_l2 = Upsample(base_ch * 2, base_ch)
        self.reconstruction_l1 = ReconstructionModule(feat_channels=base_ch * 2)
        self.recon_head = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, img_ch, 3, padding=1),
        )

    def forward(self, F_count, F_polarity, x_img):
        """Restore RGB images from Count [N,6,H,W], Polarity [N,6,H,W] and blurred RGB [N,3,H,W]."""
        e1 = self.init_evt(F_polarity)
        a1 = self.cgefm_l1(F_count, e1)
        i1 = self.init_img(x_img)
        b1 = self.sadbct_l1(i1, a1)
        f_count_l2 = F.avg_pool2d(F_count, 2) * 4
        a1_d = self.res_evt_l2(self.down_evt_l1(a1))
        i1_d = self.res_img_l2(self.down_img_l1(b1))
        a2 = self.cgefm_l2(f_count_l2, a1_d)
        b2 = self.sadbct_l2(i1_d, a2)
        f_count_l3 = F.avg_pool2d(f_count_l2, 2) * 4
        a2_d = self.res_evt_l3(self.down_evt_l2(a2))
        i2_d = self.res_img_l3(self.down_img_l2(b2))
        a3 = self.cgefm_l3(f_count_l3, a2_d)
        b3 = self.sadbct_l3(i2_d, a3)
        u3 = self.up_l3(b3)
        cat2 = torch.cat([u3, b2], dim=1)
        d2 = self.reconstruction_l2(cat2)
        d2 = self.dec_reduce_l2(d2)
        u2 = self.up_l2(d2)
        cat1 = torch.cat([u2, b1], dim=1)
        d1 = self.reconstruction_l1(cat1)
        out = self.recon_head(d1)
        return x_img + out
