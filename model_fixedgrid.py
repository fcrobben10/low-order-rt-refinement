r"""
V3-FixedGrid: R2#3 消融 —— 隔离"隐式坐标解码"与"几何通路"两个变量
  与 model_v3.py 的唯一区别: query() 不再对任意坐标插值输出, 而是一次性在整张
  256x256 网格上解码。GeoEncoder、LIIF 电波编码器、out_head、损失、训练数据
  全部与 V3 相同, 逐行对照可见改动仅限 query() 一处。

  V3        : gen_feat 一次 -> query(任意坐标) 可多次、可只查 ROI 子集
  这个版本   : gen_feat 一次 -> decode_grid() 一次性输出整张 [B,1,256,256]

  用法(训练): python train_fixedgrid.py --seed 0 --iters 6000

=========================================================================
新增: 几何分辨率消融开关 (环境变量 FG_GEO), 默认 'full' = 原行为不变
=========================================================================
论文标题声称的是 FULL-RESOLUTION geometry conditioning, 所以消融必须精确
对上"全分辨率"这个词, 而不是笼统地"有没有几何通路"。

  FG_GEO=full   (默认) 几何图以原生 256x256 送入 GeoEncoder。完全等同于
                改动前的行为, 逐位一致。
  FG_GEO=coarse 几何图先 area 降采样到 64x64, 再双线性插回 256x256, 然后
                才送入 GeoEncoder。GeoEncoder 本身、其参数、out_head、
                整个前向图全部不变 —— 参数量一个字节都不差。被拿掉的只有
                全分辨率几何细节本身。
  FG_GEO=none   几何输入置零。作为下界参考, 会掉参数利用率但不掉参数量。

为什么必须是 'coarse' 而不是直接删掉 GeoEncoder:
  直接删掉会同时删掉约 0.47 M 参数 (7.74 M -> 7.27 M), 审稿人一句"当然差,
  它小了 6%"就能推翻结论 —— 这正是原文 V2 那一臂当初要防的混淆。参数完全
  相同、只有信息不同, 才是能做到的最干净的对照。

  注意模型本来就能从 lr_input 里拿到粗几何 (dist_lr / mask_lr), 所以
  'coarse' 臂不是"没有几何", 而是"只有粗分辨率几何" —— 这恰好就是标题
  里 full-resolution 三个字要证明的东西。

保存为: D:\paper2\code_working\mycode\model_fixedgrid.py
"""
import sys, os
LIIF_REPO = r"D:\paper2\code_working\liif-main\liif-main"
sys.path.insert(0, LIIF_REPO)

import torch
import torch.nn as nn
import torch.nn.functional as F
import models
from utils import make_coord

# 与 model_v3.py 完全一致的超参, 确保参数量可比
ENC_FEATS, ENC_BLOCKS = 128, 24
FEAT_DIM = 32
GEO_CH, GEO_BASE = 32, 32

# 几何分辨率消融开关: 'full' | 'coarse' | 'none'
GEO_MODE = os.environ.get('FG_GEO', 'full').lower()
GEO_COARSE_HW = (64, 64)          # 与 lr_input 的分辨率一致
assert GEO_MODE in ('full', 'coarse', 'none'), f"FG_GEO={GEO_MODE!r} 非法"

# 低保真先验消融开关: 'on' | 'off'
#   'off' 把 lr_input 的第 0 通道 (IRT2 粗图) 置零, 并关掉残差相加, 于是模型
#   只能从几何 (mask/dist, 粗与全分辨率两处) 预测 IRT4。in_adapter 的那一路
#   权重仍在、形状仍在, 参数量与 'on' 完全相同, 只是该通道的输入恒为零。
PRIOR_MODE = os.environ.get('FG_PRIOR', 'on').lower()
assert PRIOR_MODE in ('on', 'off'), f"FG_PRIOR={PRIOR_MODE!r} 非法"


def _cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.ReLU(inplace=True))


class GeoEncoder(nn.Module):
    """与 model_v3.py 中的 GeoEncoder 逐行相同, 复制过来是为了让本文件自包含、
    避免消融版意外依赖 model_v3.py 而被后续修改污染。"""
    def __init__(self, in_ch=2, out_ch=GEO_CH, base=GEO_BASE):
        super().__init__()
        self.e0 = _cbr(in_ch, base); self.e1 = _cbr(base, base*2); self.e2 = _cbr(base*2, base*4)
        self.pool = nn.MaxPool2d(2)
        self.d1 = _cbr(base*4 + base*2, base*2); self.d0 = _cbr(base*2 + base, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def _up(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, g):
        c0 = self.e0(g); c1 = self.e1(self.pool(c0)); c2 = self.e2(self.pool(c1))
        x = self.d1(self._up(c2, c1)); x = self.d0(self._up(x, c0))
        return self.out(x)


class RadioRefinerFixedGrid(nn.Module):
    """
    与 RadioRefinerV3 的差异只在 query 阶段:
      V3       : liif.query_rgb(coord, cell) 对任意坐标做隐式插值解码
      这个版本  : 把 liif 特征图直接上采样到 256x256 网格, 与 geo_feat 逐像素拼接后
                  过同一个 out_head 一次性出全图 —— 等价于换成"固定网格解码"。
    """
    def __init__(self, in_ch=3, side_ch=2, feat_dim=FEAT_DIM,
                 enc_feats=ENC_FEATS, enc_blocks=ENC_BLOCKS, geo_ch=GEO_CH,
                 use_residual=True, geo_mode=None, prior_mode=None):
        super().__init__()
        self.prior_mode = (prior_mode or PRIOR_MODE).lower()
        # 无先验时残差项没有意义 (要加的那张粗图恒为零), 一并关掉
        self.use_residual = use_residual and (self.prior_mode == 'on')
        self.geo_mode = (geo_mode or GEO_MODE).lower()
        self.in_adapter = nn.Conv2d(in_ch, 3, kernel_size=1)
        enc_spec = {'name': 'edsr-baseline',
                    'args': {'no_upsampling': True, 'n_feats': enc_feats, 'n_resblocks': enc_blocks}}
        self.radio_encoder = models.make(enc_spec)
        self.feat_proj = nn.Conv2d(enc_feats, feat_dim, kernel_size=1)
        self.geo_encoder = GeoEncoder(in_ch=side_ch, out_ch=geo_ch)
        self.out_head = nn.Sequential(
            nn.Conv2d(feat_dim + geo_ch, 128, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1))

    def _prepare_geo(self, side_hr):
        """消融的全部改动就在这一个函数里。'full' 分支是恒等映射。"""
        if self.geo_mode == 'full':
            return side_hr
        if self.geo_mode == 'none':
            return torch.zeros_like(side_hr)
        # 'coarse': 降到 64x64 再插回原分辨率, 参数与前向图完全不变,
        # 只有全分辨率几何细节被抹掉
        g = F.interpolate(side_hr, size=GEO_COARSE_HW, mode='area')
        return F.interpolate(g, size=side_hr.shape[-2:], mode='bilinear',
                             align_corners=False)

    def _prepare_lr(self, lr_input):
        """'off' 时把 IRT2 那一通道置零, 保留 dist_lr / mask_lr 两路几何。"""
        if self.prior_mode == 'on':
            return lr_input
        z = lr_input.clone()
        z[:, 0:1] = 0.0
        return z

    def gen_feat(self, lr_input, side_hr):
        lr_input = self._prepare_lr(lr_input)
        x = self.in_adapter(lr_input)
        enc_out = self.radio_encoder(x)                       # [B, enc_feats, h_lr, w_lr]
        self.geo_feat = self.geo_encoder(self._prepare_geo(side_hr))   # [B, geo_ch, 256, 256]
        self._hw = side_hr.shape[-2:]
        self.radio_feat_hr = F.interpolate(self.feat_proj(enc_out), size=self._hw,
                                            mode='bilinear', align_corners=False)
        self._lr0 = lr_input[:, 0:1]

    def decode_grid(self):
        """一次性解码整张网格, 返回 [B, 1, H, W]。"""
        fused = torch.cat([self.radio_feat_hr, self.geo_feat], dim=1)
        out = self.out_head(fused)
        if self.use_residual:
            coarse_hr = F.interpolate(self._lr0, size=self._hw, mode='bicubic',
                                      align_corners=False)
            out = out + coarse_hr
        return out

    def forward(self, lr_input, side_hr):
        self.gen_feat(lr_input, side_hr)
        return self.decode_grid()


if __name__ == '__main__':
    from torch.utils.data import DataLoader
    from data_pipeline import RadioMapSeerFidelity
    import time

    device = 'cuda'; SCALE, BATCH = 4, 4; H = W = 256
    print(f"FG_GEO = {GEO_MODE}   FG_PRIOR = {PRIOR_MODE}")
    torch.cuda.reset_peak_memory_stats()
    ds = RadioMapSeerFidelity(scale=SCALE, split='train')
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)

    model = RadioRefinerFixedGrid(in_ch=3, side_ch=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FixedGrid 参数量: {n_params/1e6:.4f} M")
    print("所有 FG_GEO / FG_PRIOR 组合的参数量必须完全一致, 否则消融被容量混淆。")

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train(); t0, it, losses = time.time(), 0, []
    for batch in loader:
        if it >= 60: break
        coarse = batch['coarse'].to(device); mask = batch['mask'].to(device)
        dist = batch['dist'].to(device); target = batch['target'].to(device)
        dist_lr = F.interpolate(dist, size=(64, 64), mode='area')
        mask_lr = F.interpolate(mask, size=(64, 64), mode='area')
        lr_input = torch.cat([coarse, dist_lr, mask_lr], dim=1)
        side_hr = torch.cat([mask, dist], dim=1)
        pred = model(lr_input, side_hr)
        loss = F.l1_loss(pred, target)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        if it % 20 == 0:
            print(f"  step {it:3d}/60  L1={loss.item():.5f}")
        it += 1
    print("-"*52)
    print(f"冒烟 60 步用时 {time.time()-t0:.1f}s")
    print(f"L1 loss: 开始 {sum(losses[:20])/20:.5f}  ->  结束 {sum(losses[-20:])/20:.5f}")
    print(">>> FixedGrid 冒烟通过 <<<")
