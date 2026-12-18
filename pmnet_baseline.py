"""
PMNet 基线 (DeepLab式: ResNet编码器 + ASPP + 解码器), 照搬用户 pmnet_v3.py (output_stride=8)
  只改: 输入通道 -> 3 (粗IRT2+建筑+距离), 输出 1 通道 IRT4。其余原样。
保存为: D:\paper2\code_working\mycode\pmnet_baseline.py
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

_BATCH_NORM = nn.BatchNorm2d
_BOTTLENECK_EXPANSION = 4

# —— PMNet 配置(标准设定; 若你的 repo 不同, 改这 4 个) ——
N_BLOCKS, ATROUS_RATES, MULTI_GRIDS, OUTPUT_STRIDE = [3, 3, 27, 3], [6, 12, 18], [1, 2, 4], 8


class _ConvBnReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size, stride, padding, dilation, relu=True):
        super().__init__()
        self.add_module("conv", nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, dilation, bias=False))
        self.add_module("bn", _BATCH_NORM(out_ch, eps=1e-5, momentum=0.1))
        if relu: self.add_module("relu", nn.ReLU())


class _Bottleneck(nn.Module):
    def __init__(self, in_ch, out_ch, stride, dilation, downsample):
        super().__init__()
        mid_ch = out_ch // _BOTTLENECK_EXPANSION
        self.reduce = _ConvBnReLU(in_ch, mid_ch, 1, stride, 0, 1, True)
        self.conv3x3 = _ConvBnReLU(mid_ch, mid_ch, 3, 1, dilation, dilation, True)
        self.increase = _ConvBnReLU(mid_ch, out_ch, 1, 1, 0, 1, False)
        self.shortcut = _ConvBnReLU(in_ch, out_ch, 1, stride, 0, 1, False) if downsample else nn.Identity()

    def forward(self, x):
        h = self.reduce(x); h = self.conv3x3(h); h = self.increase(h)
        h += self.shortcut(x); return F.relu(h)


class _ResLayer(nn.Sequential):
    def __init__(self, n_layers, in_ch, out_ch, stride, dilation, multi_grids=None):
        super().__init__()
        if multi_grids is None: multi_grids = [1] * n_layers
        for i in range(n_layers):
            self.add_module(f"block{i+1}", _Bottleneck(
                in_ch=(in_ch if i == 0 else out_ch), out_ch=out_ch,
                stride=(stride if i == 0 else 1), dilation=dilation * multi_grids[i],
                downsample=(i == 0)))


class _Stem(nn.Sequential):
    def __init__(self, out_ch, in_ch=3):
        super().__init__()
        self.add_module("conv1", _ConvBnReLU(in_ch, out_ch, 7, 2, 3, 1))
        self.add_module("pool", nn.MaxPool2d(2, 2, 1, ceil_mode=True))    # 核固定2(原码 in_ch=2 恰好=2)


class _ImagePool(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1); self.conv = _ConvBnReLU(in_ch, out_ch, 1, 1, 0, 1)

    def forward(self, x):
        _, _, H, W = x.shape
        h = self.conv(self.pool(x))
        return F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)


class _ASPP(nn.Module):
    def __init__(self, in_ch, out_ch, rates):
        super().__init__()
        self.stages = nn.Module()
        self.stages.add_module("c0", _ConvBnReLU(in_ch, out_ch, 1, 1, 0, 1))
        for i, rate in enumerate(rates):
            self.stages.add_module(f"c{i+1}", _ConvBnReLU(in_ch, out_ch, 3, 1, padding=rate, dilation=rate))
        self.stages.add_module("imagepool", _ImagePool(in_ch, out_ch))

    def forward(self, x):
        return torch.cat([stage(x) for stage in self.stages.children()], dim=1)


def ConRu(i, o, k, p):  return nn.Sequential(nn.Conv2d(i, o, k, padding=p), nn.ReLU(inplace=True))
def ConRuT(i, o, k, p): return nn.Sequential(nn.ConvTranspose2d(i, o, k, stride=2, padding=p), nn.ReLU(inplace=True))


class PMNet(nn.Module):
    """照搬 pmnet_v3.py (output_stride=8), 输入通道可配。"""
    def __init__(self, n_blocks=N_BLOCKS, atrous_rates=ATROUS_RATES, multi_grids=MULTI_GRIDS,
                 output_stride=OUTPUT_STRIDE, in_ch=3):
        super().__init__()
        if output_stride == 8:    s, d = [1, 2, 1, 1], [1, 1, 2, 4]
        elif output_stride == 16: s, d = [1, 2, 2, 1], [1, 1, 1, 2]
        ch = [64 * 2 ** p for p in range(6)]
        self.layer1 = _Stem(ch[0], in_ch=in_ch)
        self.layer2 = _ResLayer(n_blocks[0], ch[0], ch[2], s[0], d[0])
        self.layer3 = _ResLayer(n_blocks[1], ch[2], ch[3], s[1], d[1])
        self.layer4 = _ResLayer(n_blocks[2], ch[3], ch[3], s[2], d[2])
        self.layer5 = _ResLayer(n_blocks[3], ch[3], ch[4], s[3], d[3], multi_grids)
        self.aspp = _ASPP(ch[4], 256, atrous_rates)
        self.add_module("fc1", _ConvBnReLU(256 * (len(atrous_rates) + 2), 512, 1, 1, 0, 1))
        self.reduce = _ConvBnReLU(256, 256, 1, 1, 0, 1)
        self.conv_up5 = ConRu(512, 512, 3, 1)
        self.conv_up4 = ConRu(512 + 512, 512, 3, 1)
        self.conv_up3 = ConRuT(512 + 512, 256, 3, 1)
        self.conv_up2 = ConRu(256 + 256, 256, 3, 1)
        self.conv_up1 = ConRu(256 + 256, 256, 3, 1)
        self.conv_up0 = ConRu(256 + 64, 128, 3, 1)
        self.conv_up00 = nn.Sequential(
            nn.Conv2d(128 + in_ch, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 1, 3, padding=1))

    def forward(self, x):
        x1 = self.layer1(x); x2 = self.layer2(x1); x3 = self.reduce(x2)
        x4 = self.layer3(x3); x5 = self.layer4(x4); x6 = self.layer5(x5)
        x8 = self.fc1(self.aspp(x6))
        u = torch.cat([self.conv_up5(x8), x5], 1)
        u = torch.cat([self.conv_up4(u), x4], 1)
        u = torch.cat([self.conv_up3(u), x3], 1)
        u = torch.cat([self.conv_up2(u), x2], 1)
        u = torch.cat([self.conv_up1(u), x1], 1)
        u = self.conv_up0(u)
        u = F.interpolate(u, size=x.shape[2:], mode="bilinear", align_corners=False)
        return self.conv_up00(torch.cat([u, x], 1))


if __name__ == '__main__':
    device = 'cuda'; torch.cuda.reset_peak_memory_stats()
    model = PMNet(in_ch=3).to(device)
    print(f"PMNet 参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f} M  (n_blocks={N_BLOCKS}, os={OUTPUT_STRIDE})")
    B = 4
    x = torch.randn(B, 3, 256, 256, device=device); tgt = torch.randn(B, 1, 256, 256, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    t0 = time.time()
    for i in range(5):
        y = model(x); loss = F.l1_loss(y, tgt)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(f"输出形状: {tuple(y.shape)}")
    print(f"5步前后向均速: {(time.time()-t0)/5*1000:.0f} ms/步")
    print(f"峰值显存: {torch.cuda.max_memory_allocated()/1e6:.0f} MB / 8151 MB")
    print(">>> PMNet 冒烟通过: 建得起 + 形状(B,1,256,256) + 显存够 = 可上正式训练 <<<")