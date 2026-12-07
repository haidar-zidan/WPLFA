"""LNG-SWR-ResUNet18.

The three defence modules follow Lu et al. (2025), arXiv:2511.16162,
Section III, as closely as the paper specifies:

  SWR (Sec. III-1, Eq. 1-12)
      fixed orthonormal wavelet DWT; LL preserved; HH set to zero; LH and HL
      re-weighted by a 1x1 convolution of the band itself followed by a
      sigmoid (Eq. 5-6); iDWT; then TWO 3x3-BN-ReLU branches, one on the
      reconstruction and one on the raw input, combined by SUM fusion
      f0 = f0_raw + f0_rec (Eq. 11-12).
  NIU (Sec. III-2, Eq. 13b, 16d)
      absolute zero-mean Gaussian noise sigma_l = gamma_l * sigma_0 added to
      the INPUT of each encoder/decoder conv block, training mode only;
      sigma = 0.03 for LIDC-IDRI (their Fig. 8). Not used inside SWR.
  DMF (Sec. III-4, Eq. 14-15)
      parallel strip convolutions {1x3, 1x5, 3x1, 5x1} at intermediate width
      C_B/|K|, concatenated, projected by 1x1-BN-ReLU, added residually.

Deliberate deviations from the paper, to be stated in the manuscript:
  * encoder is an ImageNet-pretrained ResNet-18 instead of a plain U-Net
    trained from scratch, so the SWR fusion width is 3 and the pretrained
    7x7 stem is reused unchanged;
  * the decoder upsamples with the transposed convolution the paper lists as
    its optional variant, not bilinear interpolation, because bilinear
    upsampling has no deterministic CUDA backward kernel and the attack
    requires reproducible input gradients.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import haar


def conv_bn_relu(cin, cout, k=3):
    if isinstance(k, int):
        k = (k, k)
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=(k[0] // 2, k[1] // 2),
                                   bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class NIU(nn.Module):
    """h + eps, eps ~ N(0, sigma^2 I); identity outside training mode."""

    def __init__(self, sigma):
        super().__init__()
        self.sigma = float(sigma)

    def forward(self, x):
        if not self.training or self.sigma <= 0:
            return x
        return x + self.sigma * torch.randn_like(x)

    def extra_repr(self):
        return f"sigma={self.sigma}"


class SWR(nn.Module):
    """Prior-guided selective wavelet reconstruction (Lu et al., Eq. 1-12)."""

    def __init__(self, in_ch=1, out_ch=3, wavelet="haar", levels=1):
        super().__init__()
        self.wavelet, self.levels = wavelet, levels
        self.gate_lh = nn.ModuleList(nn.Conv2d(in_ch, in_ch, 1) for _ in range(levels))
        self.gate_hl = nn.ModuleList(nn.Conv2d(in_ch, in_ch, 1) for _ in range(levels))
        self.refine_rec = conv_bn_relu(in_ch, out_ch, 3)
        self.refine_raw = conv_bn_relu(in_ch, out_ch, 3)

    def forward(self, x):
        bands = haar.dwt(x, self.wavelet, self.levels)
        gated = {"LL": bands["LL"]}
        for j in range(1, self.levels + 1):
            sfx = "" if self.levels == 1 else f"_{j}"
            lh, hl = bands[f"LH{sfx}"], bands[f"HL{sfx}"]
            gated[f"LH{sfx}"] = torch.sigmoid(self.gate_lh[j - 1](lh)) * lh
            gated[f"HL{sfx}"] = torch.sigmoid(self.gate_hl[j - 1](hl)) * hl
            gated[f"HH{sfx}"] = None                      # suppressed
        x_rec = haar.idwt(gated, self.wavelet, self.levels)
        return self.refine_raw(x) + self.refine_rec(x_rec)   # sum fusion


class DMF(nn.Module):
    """Dynamic multi-scale fusion at the bottleneck (Lu et al., Eq. 14-15)."""

    def __init__(self, ch, kernels=((1, 3), (1, 5), (3, 1), (5, 1))):
        super().__init__()
        inter = max(ch // len(kernels), 1)
        self.branches = nn.ModuleList(conv_bn_relu(ch, inter, tuple(k)) for k in kernels)
        self.proj = nn.Sequential(nn.Conv2d(inter * len(kernels), ch, 1, bias=False),
                                  nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.kernels = tuple(tuple(k) for k in kernels)

    def forward(self, x):
        u = torch.cat([br(x) for br in self.branches], dim=1)
        return self.proj(u) + x


class DecoderBlock(nn.Module):
    """Upsample, concatenate the skip, inject noise, then a DoubleConv."""

    def __init__(self, cin, cskip, cout, sigma):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cin // 2, 2, stride=2)
        self.niu = NIU(sigma)
        self.conv = nn.Sequential(conv_bn_relu(cin // 2 + cskip, cout),
                                  conv_bn_relu(cout, cout))

    def forward(self, x, skip):
        z = torch.cat([self.up(x), skip], dim=1)
        return self.conv(self.niu(z))


class LNGSWRResUNet18(nn.Module):
    def __init__(self, pretrained=True, niu_sigma=0.03, niu_gamma=(1., 1., 1., 1.),
                 swr_refine_channels=3, wavelet="haar", wavelet_levels=1,
                 dmf_kernels=((1, 3), (1, 5), (3, 1), (5, 1))):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        enc = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        c = swr_refine_channels
        self.swr = SWR(1, c, wavelet, wavelet_levels)
        if c != 3:
            w = enc.conv1.weight.data
            enc.conv1 = nn.Conv2d(c, 64, 7, stride=2, padding=3, bias=False)
            enc.conv1.weight.data = w.mean(1, keepdim=True).repeat(1, c, 1, 1) * (3.0 / c)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)      # 64, /2
        self.pool = enc.maxpool
        self.stages = nn.ModuleList([enc.layer1, enc.layer2, enc.layer3, enc.layer4])
        g = list(niu_gamma) + [niu_gamma[-1]] * 4
        self.niu_enc = nn.ModuleList([NIU(niu_sigma * g[i]) for i in range(4)])
        self.dmf = DMF(512, dmf_kernels)
        s = niu_sigma
        self.dec4 = DecoderBlock(512, 256, 256, s)
        self.dec3 = DecoderBlock(256, 128, 128, s)
        self.dec2 = DecoderBlock(128, 64, 64, s)
        self.dec1 = DecoderBlock(64, 64, 64, s)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv0 = conv_bn_relu(32, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            raise ValueError(f"input size must be a multiple of 32, got {h}x{w}")
        x0 = self.stem(self.swr(x))
        feats, z = [], self.pool(x0)
        for stage, niu in zip(self.stages, self.niu_enc):
            z = stage(niu(z))          # noise on the block INPUT, as in Eq. 13b
            feats.append(z)
        x1, x2, x3, x4 = feats
        d = self.dec4(self.dmf(x4), x3)
        d = self.dec3(d, x2)
        d = self.dec2(d, x1)
        d = self.dec1(d, x0)
        return self.head(self.conv0(self.up0(d)))


def build_model(cfg):
    return LNGSWRResUNet18(
        pretrained=cfg.pretrained, niu_sigma=cfg.niu_sigma, niu_gamma=cfg.niu_gamma,
        swr_refine_channels=cfg.swr_refine_channels, wavelet=cfg.wavelet,
        wavelet_levels=cfg.wavelet_levels, dmf_kernels=cfg.dmf_kernels)
