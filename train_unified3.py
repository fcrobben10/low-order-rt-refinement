# -*- coding: utf-8 -*-
r"""
train_unified3.py  —— 统一训练 / 评估脚本 第 3 版            版本 v3 (2026-11-29)
新文件: 原来的 train_unified.py (v2) 原样保留, 第 5~12 批和第一次测试集评估都由它完成; 不需要备份或替换。
=====================================================================
改动记录 (本文件是 v2 的超集: 对已有运行的行为和运行名完全相同, 同一个 runs\ 文件夹里的结果照常识别):
  v3 2026-11-29  新增 --data_div k (默认 1): 只用 1/k 的训练图 (按图抽, 固定随机种子 20261129,
                 不同 k 的子集互相嵌套: 1/16 ⊂ 1/8 ⊂ 1/4 ⊂ 1/2), 用于数据效率曲线;
                 k > 1 时运行名加 _d<k>, summary.json 增加 data_div 与 n_train_pairs 两项。
                 k = 1 时行为与运行名和 v2 完全相同, 已有结果照常识别。
  v2 2026-11-27  --prior off 放开给 wnet / pmnet: 低保真图置零、不加残差, 即只从
                 建筑图 + 距离图出图 (RadioUNet 的原始任务), 作为"只用几何"参照点。
                 --prior off 与 --res 同时给出会报错 (基底恒为零, 残差无意义)。
                 只改了 parse_args 里的参数校验与本说明; 前向、损失、评估、运行名
                 规则逐行未动, 所以 v1 在 runs 目录下跑出的结果照常被识别和跳过。
  v1 2026-11-27  第 5 批所用版本 (新增 --geo / --prior 两个 ours 消融开关)。
放到:  D:\paper2\code_working\mycode20261126\train_unified3.py   (与 run_batch4.py 同目录)
依赖: model_fixedgrid.py  wnet_baseline.py  pmnet_baseline.py —— 默认到旧目录
      D:\paper2\code_working\mycode 里找 (可用 --code_dir 改), 不用挪文件
数据: pack_data.py 打包出的 E:\data\packed   (--packed 可改)

单个实验的命令示例 (PowerShell):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe train_unified3.py --model ours --mode x1 --ladder L3 --steps 12000
一般不用直接敲它, 用 run_pilot.py 一次跑完试点即可。

--- 与你旧脚本相比, 统一了什么 (这些是审稿人最容易抓的公平性问题) -----------
 1. 损失: 所有方法一律用 "街道像素上的 L1 + lam*MSE" (lam=10, WNet 两级都监督)。
    旧代码里 ours 的损失是对整张图(含建筑像素)算的, 论文 §3.4 却写 "averaged over street
    pixels"; WNet 只用 MSE, PMNet 只用 L1。现在代码与论文文字一致, 且各方法同损失。
 2. 优化: Adam, lr=1e-4, 余弦退火, batch=4 —— 与旧协议相同, 步数用 --steps 指定。
 3. 评估: 街道像素, 预测一律夹到 [0,1]; 按遮挡深度 o=0 / o=1 / o>=2 分层 + 全部。
 4. 选模型: 每 --eval_every 步在验证子集 (70 张图 x 8 个发射机 = 560 对) 上评一次,
    保存 best.pth; 测试集只在 --eval_test 时用一次。
 5. 数据: 56080 对 (train 44880 / val 5600 / test 5600), 输入阶梯 --ladder:
        L3: 旧 IRT2 -> IRT4HighRes     L2: IRT2HighRes -> IRT4HighRes

--- 输入模式 --mode ----------------------------------------------------------
  x4   旧设定: IRT2 先 area 下采样到 64x64 (粗场), 电波支路吃 [粗场, D, G] 的 64x64 版本,
       残差基底 = 粗场的 bicubic 上采样。 WNet/PMNet 吃 [bicubic(粗场), G, D]。
  x1   原生 256x256 输入: 电波支路仍吃 area 下采样版 (编码器开销不变), 但残差基底
       = 原生 IRT2。 WNet/PMNet 吃 [原生 IRT2, G, D]。   (只有 ours 的基底/粗场不同)
  x1f  同 x1, 另外把原生 IRT2 作为第 3 个通道送进全分辨率几何支路 (仅 ours)。
--res  基线 (WNet/PMNet) 也只预测相对基底(x4: bicubic 粗场; x1: 原生 IRT2)的残差,
       即给基线同样的残差结构, 用来隔离 "残差形式" 与 "架构" 两个因素。
--geo 4m     (仅 ours) 消融: 全分辨率支路里的 G、D 先 area 降到 64x64 再双线性插回 256,
             参数与结构不变, 原生 IRT2 通道 (x1f) 不动 —— 与旧 FG_GEO=coarse 同一做法。
--prior off  消融: 低保真图在所有入口 (电波支路/全分辨率支路/残差基底) 置零,
             即只从几何预测高保真图; 参数与结构不变。v2 起 wnet / pmnet 也可用
             (输入 [0, G, D], 直接预测绝对图), 不能与 --res 同用。

--- 输出 (runs\<运行名>\ 下) --------------------------------------------------
  curve.csv       每次验证的 步数/训练损失/验证 MAE,RMSE/各层 MAE (收敛曲线)
  best.pth last.pth   最优(按验证全局 MAE)与最近检查点 (last 可断点续训)
  summary.json    参数量/训练用时/最优步/验证结果/零线(identity)与 bicubic 基线/推理延迟
  test_perpair.npz / test_summary.json   仅 --eval_test: 测试集逐对 (S,Q,C) 误差和 (供
                  Wilcoxon / 置信区间) 与汇总; 命令: ... --eval_test  (只跑一次, 读 best.pth)
"""
__version__ = '3'
import os, sys, time, json, argparse, random, gc
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
# 旧模型文件 (model_fixedgrid.py / wnet_baseline.py / pmnet_baseline.py) 所在目录;
# 也可以用 --code_dir 或环境变量 PAPER2_CODE_DIR 指定
CODE_DIR = os.environ.get('PAPER2_CODE_DIR', r'D:\paper2\code_working\mycode')


def add_code_dir(d):
    if d and os.path.isdir(d) and d not in sys.path:
        sys.path.append(d)


def import_model(module, cls):
    try:
        mod = __import__(module)
    except ModuleNotFoundError as ex:
        raise ModuleNotFoundError(
            f'找不到 {module}.py。已搜索: {HERE} 以及 --code_dir 指定的目录。'
            f'请用 --code_dir 指到旧代码目录 (默认 {CODE_DIR})') from ex
    return getattr(mod, cls)

SIZE = 256
DB = 100.0
LADDERS = {'L3': ('old2', 'hr4'), 'L2': ('hr2', 'hr4')}      # 输入档, 目标档
STRATA = ('o=0', 'o=1', 'o>=2', 'all')


def blur4(x):
    """把 1 m 网格的图抹成 4 m 有效分辨率 (形状不变), 与旧 model_fixedgrid 的 coarse 消融一致"""
    return F.interpolate(F.interpolate(x, size=(64, 64), mode='area'), size=(256, 256),
                         mode='bilinear', align_corners=False)
_YY, _XX = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)


# ====================================================================== 纯 numpy 部分
def dist_maps(tx):
    """tx: (B,2) (y,x) 像素位置 -> (B,256,256) 归一化距离, 与旧 data_pipeline 的定义一致"""
    ty = tx[:, 0].astype(np.float32)[:, None, None]
    tc = tx[:, 1].astype(np.float32)[:, None, None]
    d = np.sqrt((_YY[None] - ty) ** 2 + (_XX[None] - tc) ** 2) / (SIZE * np.sqrt(2.0))
    return d.astype(np.float32)


class Sampler:
    """按 (seed, epoch) 确定性地给出第 step 步的 batch 下标, 便于断点续训"""
    def __init__(self, idx, batch, seed):
        self.idx, self.B, self.seed = np.asarray(idx), batch, seed
        self.spe = len(self.idx) // batch
        self._e, self._perm = -1, None

    def get(self, step):
        e, p = divmod(step, self.spe)
        if e != self._e:
            self._perm = np.random.RandomState(self.seed * 100003 + e).permutation(len(self.idx))
            self._e = e
        return np.sort(self.idx[self._perm[p * self.B:(p + 1) * self.B]])


def accumulate(pred, hi, street, occ):
    """pred,hi: (B,H,W) [0,1]; street: (B,H,W) bool; occ: (B,H,W) uint8 {0,1,2}
       返回 S,Q,C: (B,4) = 逐图 [o=0, o=1, o>=2, 全部] 的 |e| 之和, e^2 之和, 像素数 (归一化单位)"""
    B = pred.shape[0]
    e = pred.astype(np.float64) - hi.astype(np.float64)
    ea, eq = np.abs(e), e * e
    S, Q, C = np.zeros((B, 4)), np.zeros((B, 4)), np.zeros((B, 4))
    for k in range(4):
        m = street if k == 3 else (street & (occ == k))
        S[:, k] = (ea * m).reshape(B, -1).sum(1)
        Q[:, k] = (eq * m).reshape(B, -1).sum(1)
        C[:, k] = m.reshape(B, -1).sum(1)
    return S, Q, C


def summarize(S, Q, C):
    c = np.maximum(C.sum(0), 1)
    return {'mae': [float(v) for v in S.sum(0) / c * DB],
            'rmse': [float(v) for v in np.sqrt(Q.sum(0) / c) * DB],
            'n': [int(v) for v in C.sum(0)]}


def fmt_sm(sm):
    return '  '.join(f'{n} {m:.3f}/{r:.3f}' for n, m, r in zip(STRATA, sm['mae'], sm['rmse']))


def run_name(a):
    tag = ('_g4m' if getattr(a, 'geo', 'full') == '4m' else '') + \
          ('_np' if getattr(a, 'prior', 'on') == 'off' else '') + \
          (f"_d{a.data_div}" if getattr(a, 'data_div', 1) > 1 else '')
    return f"{a.ladder}_{a.model}_{a.mode}{'r' if a.res else ''}{tag}_n{a.steps}_s{a.seed}"


def subset_train(data, div, seed=20261129):
    """按图抽 1/div 的训练图 (固定随机排列取前缀, 所以不同 div 的子集互相嵌套)"""
    maps = np.asarray(data.pairs[data.train_idx, 0])
    um = np.unique(maps)
    perm = np.random.RandomState(seed).permutation(len(um))
    keep = um[perm[:int(np.ceil(len(um) / div))]]
    return data.train_idx[np.isin(maps, keep)], len(keep), len(um)


class Packed:
    def __init__(self, root, ladder):
        lo_name, hi_name = LADDERS[ladder]

        def L(f, mm=False):
            return np.load(os.path.join(root, f + '.npy'), mmap_mode='r' if mm else None)
        self.pairs, self.split, self.tx, self.bld = L('pairs'), L('split'), L('tx'), L('bld')
        self.lo, self.hi = L('gain_' + lo_name, True), L('gain_' + hi_name, True)
        self.train_idx = np.flatnonzero(self.split == 0)
        self.val_idx, self.test_idx = L('val_sub_idx'), L('test_idx')
        self.occ_val, self.occ_test = L('occ_val'), L('occ_test', True)

    def fetch(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        return {'lo': np.array(self.lo[idx]), 'hi': np.array(self.hi[idx]),
                'g': np.array(self.bld[self.pairs[idx, 0]]), 'd': dist_maps(self.tx[idx])}

    def batch(self, idx, device):
        n = self.fetch(idx)

        def u8(x):
            return torch.from_numpy(x).to(device).float().div_(255.0).unsqueeze(1)
        b = {'lo': u8(n['lo']), 'hi': u8(n['hi']),
             'g': torch.from_numpy(n['g']).to(device).float().unsqueeze(1),
             'd': torch.from_numpy(n['d']).to(device).unsqueeze(1)}
        b['street'] = b['g'] < 0.5
        return b


# ====================================================================== 模型封装
class SimpleRunner:
    """零线 / bicubic 基线, 不含可学习参数"""
    def __init__(self, kind):
        self.kind = kind

    def eval(self):
        pass

    def predict(self, b):
        lo = b['lo']
        if self.kind == 'identity':
            return lo
        coarse = F.interpolate(lo, size=(64, 64), mode='area')
        return F.interpolate(coarse, size=(SIZE, SIZE), mode='bicubic', align_corners=False)


class Runner:
    def __init__(self, model, mode, res, device, geo='full', prior='on'):
        self.kind, self.mode, self.res, self.geo, self.prior = model, mode, res, geo, prior
        if model == 'ours':
            RadioRefinerFixedGrid = import_model('model_fixedgrid', 'RadioRefinerFixedGrid')

            class _Ours(RadioRefinerFixedGrid):
                def forward_base(self, lr_input, side_hr, base_hr):
                    """与父类 forward 唯一区别: 残差基底由外部给 (原生分辨率 IRT2)"""
                    self.gen_feat(lr_input, side_hr)
                    fused = torch.cat([self.radio_feat_hr, self.geo_feat], dim=1)
                    return self.out_head(fused) + base_hr
            self.net = _Ours(in_ch=3, side_ch=3 if mode == 'x1f' else 2)
        elif model == 'wnet':
            WNet = import_model('wnet_baseline', 'WNet')
            self.net = WNet(in_ch=3, base=64)
        else:
            PMNet = import_model('pmnet_baseline', 'PMNet')
            self.net = PMNet(in_ch=3)
        self.net.to(device)

    def train(self):
        self.net.train()

    def eval(self):
        self.net.eval()

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def forward(self, b):
        """返回预测列表 (WNet 两级, 其余一个), 最后一个是最终输出"""
        lo, g, d = b['lo'], b['g'], b['d']
        if self.prior == 'off':
            lo = torch.zeros_like(lo)
        coarse = F.interpolate(lo, size=(64, 64), mode='area')
        if self.kind == 'ours':
            lr = torch.cat([coarse, F.interpolate(d, size=(64, 64), mode='area'),
                            F.interpolate(g, size=(64, 64), mode='area')], dim=1)
            gf, df = (g, d) if self.geo == 'full' else (blur4(g), blur4(d))
            if self.mode == 'x4':
                return [self.net(lr, torch.cat([gf, df], dim=1))]
            side = torch.cat([gf, df, lo], dim=1) if self.mode == 'x1f' else torch.cat([gf, df], dim=1)
            return [self.net.forward_base(lr, side, lo)]
        if self.mode == 'x4':
            base = F.interpolate(coarse, size=(SIZE, SIZE), mode='bicubic',
                                 align_corners=False).clamp(0, 1)
        else:
            base = lo
        x = torch.cat([base, g, d], dim=1)
        if self.kind == 'wnet':
            if not self.res:
                y1, y2 = self.net(x)
                return [y1, y2]
            y1 = self.net.net1(x) + base
            y2 = self.net.net2(torch.cat([x, y1], dim=1)) + base
            return [y1, y2]
        out = self.net(x)
        return [out + base] if self.res else [out]

    def predict(self, b):
        return self.forward(b)[-1]


def masked_loss(preds, hi, street, lam):
    n = street.sum().float().clamp_min(1.0)
    tot = 0.0
    for p in preds:
        e = (p - hi) * street
        tot = tot + e.abs().sum() / n + lam * (e ** 2).sum() / n
    return tot


@torch.no_grad()
def evaluate(runner, data, idx, occ, device, bs=8):
    runner.eval()
    n = len(idx)
    S, Q, C = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4))
    for s in range(0, n, bs):
        e = min(s + bs, n)
        b = data.batch(idx[s:e], device)
        pred = runner.predict(b).clamp(0, 1)[:, 0].float().cpu().numpy()
        hi = b['hi'][:, 0].cpu().numpy()
        street = b['street'][:, 0].cpu().numpy()
        S[s:e], Q[s:e], C[s:e] = accumulate(pred, hi, street, np.array(occ[s:e]))
    return S, Q, C


@torch.no_grad()
def measure_latency(runner, data, device, n_warm=10, n_run=30):
    b = data.batch(data.val_idx[:1], device)
    runner.eval()
    for _ in range(n_warm):
        runner.predict(b)
    if device == 'cuda':
        torch.cuda.synchronize()
    ts = []
    for _ in range(n_run):
        t0 = time.perf_counter()
        runner.predict(b)
        if device == 'cuda':
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def tload(path, dev):
    try:
        return torch.load(path, map_location=dev, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=dev)


class Log:
    def __init__(self, path):
        self.f = open(path, 'a', encoding='utf-8')

    def __call__(self, *x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        self.f.write(s + '\n')
        self.f.flush()

    def close(self):
        self.f.close()


def write_curve(path, hist):
    keys = ['step', 'loss', 'mae', 'rmse', 'mae_o0', 'mae_o1', 'mae_o2', 'lr', 'train_min']
    with open(path, 'w', encoding='utf-8') as f:
        f.write(','.join(keys) + '\n')
        for h in hist:
            f.write(','.join(f'{h[k]:.6g}' for k in keys) + '\n')


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ladder', default='L3', choices=list(LADDERS))
    ap.add_argument('--model', default='ours', choices=['ours', 'wnet', 'pmnet'])
    ap.add_argument('--mode', default='x1', choices=['x4', 'x1', 'x1f'])
    ap.add_argument('--res', action='store_true')
    ap.add_argument('--geo', default='full', choices=['full', '4m'])
    ap.add_argument('--prior', default='on', choices=['on', 'off'])
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lam', type=float, default=10.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--runs_dir', default=os.path.join(HERE, 'runs'))
    ap.add_argument('--code_dir', default=CODE_DIR)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--eval_test', action='store_true')
    ap.add_argument('--force_test', action='store_true')
    ap.add_argument('--no_resume', action='store_true')
    ap.add_argument('--data_div', type=int, default=1, help='只用 1/k 的训练图 (按图抽, 嵌套子集)')
    a = ap.parse_args(argv)
    if a.data_div < 1:
        ap.error('--data_div 必须 >= 1')
    if a.mode == 'x1f' and a.model != 'ours':
        ap.error('--mode x1f 只适用于 --model ours')
    if a.res and a.model == 'ours':
        ap.error('--res 只适用于 wnet / pmnet')
    if a.model != 'ours' and a.geo != 'full':
        ap.error('--geo 消融只适用于 ours')
    if a.prior == 'off' and a.res:
        ap.error('--prior off 时残差基底恒为零, --res 没有意义, 请去掉 --res')
    return a


# ====================================================================== 测试集 (只评一次)
def run_test(a, runner, data, rdir, log, dev, summary):
    out = os.path.join(rdir, 'test_perpair.npz')
    if os.path.exists(out) and not a.force_test:
        log(f'测试集已经评过 ({out}); 要重评请加 --force_test'); return
    best_path = os.path.join(rdir, 'best.pth')
    runner.net.load_state_dict(tload(best_path, dev))
    log('=' * 70); log('  [!] 正在测试集上评测 —— 整个流程只做这一次'); log('=' * 70)
    idx, occ = data.test_idx, data.occ_test
    S, Q, C = evaluate(runner, data, idx, occ, dev)
    Si, Qi, Ci = evaluate(SimpleRunner('identity'), data, idx, occ, dev)
    Sb, Qb, Cb = evaluate(SimpleRunner('bicubic4'), data, idx, occ, dev)
    np.savez_compressed(out, idx=idx, pairs=data.pairs[idx], S=S, Q=Q, C=C,
                        S_id=Si, Q_id=Qi, C_id=Ci, S_bic=Sb, Q_bic=Qb, C_bic=Cb)
    sm, smi, smb = summarize(S, Q, C), summarize(Si, Qi, Ci), summarize(Sb, Qb, Cb)
    log(f'[测试 {len(idx)} 对]  MAE/RMSE (dB)')
    log('  模型      ', fmt_sm(sm)); log('  零线      ', fmt_sm(smi)); log('  bicubic x4', fmt_sm(smb))
    with open(os.path.join(rdir, 'test_summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'run': run_name(a), 'n_pairs': int(len(idx)), 'model': sm, 'identity': smi,
                   'bicubic4': smb}, f, indent=1, ensure_ascii=False)


# ====================================================================== 主流程
def run(a):
    add_code_dir(a.code_dir)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    name = run_name(a)
    rdir = os.path.join(a.runs_dir, ('_smoke_' if a.smoke else '') + name)
    os.makedirs(rdir, exist_ok=True)
    log = Log(os.path.join(rdir, 'train_log.txt'))
    sum_path = os.path.join(rdir, 'summary.json')
    best_path, last_path = os.path.join(rdir, 'best.pth'), os.path.join(rdir, 'last.pth')

    if (not a.smoke) and (not a.eval_test) and os.path.exists(sum_path):
        log(f'[{name}] 已完成 (找到 summary.json), 跳过')
        log.close()
        return json.load(open(sum_path, encoding='utf-8'))

    random.seed(a.seed); np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if dev == 'cuda':
        torch.cuda.manual_seed_all(a.seed)
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cudnn.benchmark = True

    data = Packed(a.packed, a.ladder)
    sub_msg = ''
    if a.data_div > 1:
        data.train_idx, n_keep, n_all = subset_train(data, a.data_div)
        sub_msg = f'  训练子集: 1/{a.data_div} 的训练图 ({n_keep}/{n_all} 张图, {len(data.train_idx)} 对)'
    runner = Runner(a.model, a.mode, a.res, dev, a.geo, a.prior)
    n_params = runner.n_params()
    log('=' * 70)
    log(f'[{name}]  {time.strftime("%Y-%m-%d %H:%M")}  device={dev}'
        + (f' ({torch.cuda.get_device_name(0)})' if dev == 'cuda' else ''))
    log(f'  ladder={a.ladder} model={a.model} mode={a.mode} res={a.res} geo={a.geo} prior={a.prior} '
        f'steps={a.steps} batch={a.batch} '
        f'lr={a.lr} lam={a.lam} seed={a.seed}')
    log(f'  参数量 {n_params/1e6:.3f} M;  train {len(data.train_idx)} 对, val 子集 {len(data.val_idx)} 对')
    if sub_msg:
        log(sub_msg)

    if a.eval_test:
        if not os.path.exists(best_path):
            log('!! 没有 best.pth, 先训练'); log.close(); return None
        summary = json.load(open(sum_path, encoding='utf-8')) if os.path.exists(sum_path) else {}
        run_test(a, runner, data, rdir, log, dev, summary)
        log.close()
        return summary

    val_idx, occ_val = data.val_idx, data.occ_val
    if a.smoke:
        a.steps, a.eval_every = 40, 40
        val_idx, occ_val = val_idx[:16], occ_val[:16]
    ident = summarize(*evaluate(SimpleRunner('identity'), data, val_idx, occ_val, dev))
    bic4 = summarize(*evaluate(SimpleRunner('bicubic4'), data, val_idx, occ_val, dev))
    log('  验证 零线      ', fmt_sm(ident)); log('  验证 bicubic x4', fmt_sm(bic4))

    opt = torch.optim.Adam(runner.net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    sampler = Sampler(data.train_idx, a.batch, a.seed)
    step0, hist, best, train_sec = 0, [], {'mae': 1e9, 'step': -1}, 0.0
    if (not a.smoke) and (not a.no_resume) and os.path.exists(last_path):
        ck = tload(last_path, dev)
        runner.net.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        step0, hist, best, train_sec = ck['step'], ck['hist'], ck['best'], ck['train_sec']
        log(f'  从 last.pth 恢复, 已训练 {step0} 步')

    runner.train()
    run_loss, t_run0, t_seg, t_smoke = [], time.time(), time.time(), None
    for step in range(step0, a.steps):
        b = data.batch(sampler.get(step), dev)
        loss = masked_loss(runner.forward(b), b['hi'], b['street'], a.lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        run_loss.append(float(loss.item()))
        if a.smoke and step == 4:
            t_smoke = time.time()
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            train_sec += time.time() - t_seg
            S, Q, C = evaluate(runner, data, val_idx, occ_val, dev)
            sm = summarize(S, Q, C)
            rec = {'step': step + 1, 'loss': float(np.mean(run_loss[-a.eval_every:])),
                   'mae': sm['mae'][3], 'rmse': sm['rmse'][3], 'mae_o0': sm['mae'][0],
                   'mae_o1': sm['mae'][1], 'mae_o2': sm['mae'][2],
                   'lr': float(sched.get_last_lr()[0]), 'train_min': train_sec / 60.0}
            hist.append(rec)
            flag = ''
            if rec['mae'] < best['mae']:
                best = {'mae': rec['mae'], 'step': step + 1}
                torch.save(runner.net.state_dict(), best_path)
                flag = '  <- best'
            eta = (time.time() - t_run0) / (step + 1 - step0) * (a.steps - step - 1) / 60.0
            log(f"  step {step+1:6d}/{a.steps}  loss {rec['loss']:.5f}  val MAE {rec['mae']:.3f}  "
                f"RMSE {rec['rmse']:.3f}  (o0 {rec['mae_o0']:.2f} o1 {rec['mae_o1']:.2f} o2 {rec['mae_o2']:.2f})"
                f"  已训练 {train_sec/60:.1f} 分, 预计还需 {eta:.1f} 分{flag}")
            if not a.smoke:
                torch.save({'model': runner.net.state_dict(), 'opt': opt.state_dict(),
                            'sched': sched.state_dict(), 'step': step + 1, 'hist': hist,
                            'best': best, 'train_sec': train_sec}, last_path)
                write_curve(os.path.join(rdir, 'curve.csv'), hist)
            runner.train()
            t_seg = time.time()

    peak = torch.cuda.max_memory_allocated() / 1e6 if dev == 'cuda' else 0.0
    if a.smoke:
        ms = (time.time() - t_smoke) / max(a.steps - 5, 1) * 1000.0 if t_smoke else float('nan')
        lat = measure_latency(runner, data, dev, n_warm=3, n_run=10)
        log(f'  [smoke] {ms:.0f} ms/步  峰值显存 {peak:.0f} MB  推理 {lat:.1f} ms/图  '
            f'loss {run_loss[0]:.4f} -> {run_loss[-1]:.4f}')
        log.close()
        return {'ms_per_step': ms, 'peak_mb': peak, 'latency_ms': lat,
                'loss0': run_loss[0], 'loss1': run_loss[-1]}

    runner.net.load_state_dict(tload(best_path, dev))
    sm_best = summarize(*evaluate(runner, data, val_idx, occ_val, dev))
    lat = measure_latency(runner, data, dev)
    summary = {'run': name, 'ladder': a.ladder, 'model': a.model, 'mode': a.mode, 'res': bool(a.res),
               'geo': a.geo, 'prior': a.prior,
               'seed': a.seed, 'steps': a.steps, 'batch': a.batch, 'lr': a.lr, 'lam': a.lam,
               'params_M': n_params / 1e6, 'train_min': train_sec / 60.0, 'best_step': best['step'],
               'val_best': sm_best, 'val_identity': ident, 'val_bicubic4': bic4,
               'latency_ms': lat, 'peak_mb': peak, 'hist': hist,
               'data_div': a.data_div, 'n_train_pairs': int(len(data.train_idx))}
    with open(sum_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    log('-' * 70)
    log(f'[{name}] 完成: 训练 {train_sec/60:.1f} 分, 最优步 {best["step"]}, 推理 {lat:.1f} ms/图, '
        f'峰值显存 {peak:.0f} MB')
    log('  验证(最优)     ', fmt_sm(sm_best))
    log(f'  下一步 (确定最终配置后, 只跑一次): python train_unified3.py ... --eval_test')
    log.close()
    del runner, opt, sched
    gc.collect()
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return summary


if __name__ == '__main__':
    run(parse_args())
