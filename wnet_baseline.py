"""
WNet 基线 (二级级联 U-Net, RadioUNet 那一路的经典结构) — 模型 + 冒烟
  任务对齐我们的方法: 输入 [粗IRT2上采到256, 建筑mask, 距离图] 3通道 -> 输出 IRT4 (256x256)
  这是"翻新型 CNN"基线: 给它和我们完全相同的信息, 看纯 CNN 能做到什么程度
保存为: D:\paper2\code_working\mycode\wnet_baseline.py
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(conv -> BN -> ReLU) x2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """标准 4 层下采 U-Net: in_ch -> out_ch (单通道无激活, 回归用)"""
    def __init__(self, in_ch, out_ch=1, base=64):
        super().__init__()
        self.inc = DoubleConv(in_ch, base)
        self.d1 = DoubleConv(base, base*2)
        self.d2 = DoubleConv(base*2, base*4)
        self.d3 = DoubleConv(base*4, base*8)       # 瓶颈
        self.pool = nn.MaxPool2d(2)
        self.u3 = DoubleConv(base*8 + base*4, base*4)
        self.u2 = DoubleConv(base*4 + base*2, base*2)
        self.u1 = DoubleConv(base*2 + base, base)
        self.outc = nn.Conv2d(base, out_ch, 1)

    def _up(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x):
        c0 = self.inc(x)               # 256, base
        c1 = self.d1(self.pool(c0))    # 128, 2base
        c2 = self.d2(self.pool(c1))    # 64,  4base
        c3 = self.d3(self.pool(c2))    # 32,  8base
        x = self.u3(self._up(c3, c2))  # 64,  4base
        x = self.u2(self._up(x, c1))   # 128, 2base
        x = self.u1(self._up(x, c0))   # 256, base
        return self.outc(x)            # 256, out_ch


class WNet(nn.Module):
    """二级级联: UNet1 出粗估计, UNet2 拼 [原始输入 + 粗估计] 再精修"""
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        self.net1 = UNet(in_ch, out_ch=1, base=base)
        self.net2 = UNet(in_ch + 1, out_ch=1, base=base)

    def forward(self, x):
        y1 = self.net1(x)                            # 第一级
        y2 = self.net2(torch.cat([x, y1], dim=1))    # 第二级精修
        return y1, y2                                # 两级都返回, 训练时都监督


if __name__ == '__main__':
    device = 'cuda'
    torch.cuda.reset_peak_memory_stats()
    model = WNet(in_ch=3, base=64).to(device)
    print(f"WNet 参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

    B = 4
    x = torch.randn(B, 3, 256, 256, device=device)
    tgt = torch.randn(B, 1, 256, 256, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    t0 = time.time()
    for i in range(5):
        y1, y2 = model(x)
        loss = F.mse_loss(y1, tgt) + F.mse_loss(y2, tgt)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 5 * 1000
    print(f"输出形状: y1={tuple(y1.shape)}  y2={tuple(y2.shape)}")
    print(f"5步前后向均速: {dt:.0f} ms/步")
    print(f"峰值显存: {torch.cuda.max_memory_allocated()/1e6:.0f} MB / 8151 MB")
    print(">>> WNet 冒烟通过: 实例化 + 显存装得下 + 形状对 = 基线骨架立住了 <<<")