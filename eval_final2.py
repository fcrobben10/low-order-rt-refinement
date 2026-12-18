# -*- coding: utf-8 -*-
r"""
eval_final2.py  —— 最终测试集评估 第 2 版: 每个模型只评一次           版本 v1 (2026-11-29)
=====================================================================
放到:  D:\paper2\code_working\mycode20261126\eval_final2.py
依赖:  train_unified3.py (模型与数据读取), run_batch4.py (配置表, 保证运行名一致); 都放在同一目录
与 eval_final.py 的关系: final_eval\ 文件夹、逐对文件格式、"只评一次"规则完全相同; 已评过的 24 个条目自动跳过,
      只补评新增的 PMNet 只用几何 (L2/L3 各一次) 与数据效率的 4 个运行; 报告里相应增加几行与几项检验。
运行 (PowerShell), 等所有训练都结束、GPU 空闲时再跑:
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe eval_final2.py --dry_run      先看要评哪些 (不碰测试集)
    D:\paper2\.venv\Scripts\python.exe eval_final2.py                正式评测 + 出报告
    D:\paper2\.venv\Scripts\python.exe eval_final2.py --report_only  只重出报告 (不再碰模型)

"只评一次"的保证:
  每个条目 (某个模型在某条阶梯的测试集上) 评完立即写 final_eval\<条目>.npz, 并在
  final_eval\eval_log.txt 记下首次评测时间。以后再运行, 已有结果的条目一律跳过,
  只评新训练完的; 除非显式加 --force (不要加)。测试集结果不参与任何选模型或调参。

测试集: 70 张图 x 80 个发射机 = 5600 对 (与训练、验证的图不重叠)。每对记录:
  1. 各遮挡层 (o=0 / o=1 / o>=2 / 全部) 的 |误差| 之和、误差平方和、像素数;
  2. 各层 |误差| 超过 3 / 6 / 10 dB 的像素数 (误差尾部);
  3. 覆盖判读: 以路径增益门限 -127 dB 与 -137 dB 判"有覆盖", 统计真值、输入 (廉价仿真)
     与预测三者的覆盖关系, 由此得到"输入漏判的覆盖被修复的比例"与模型新引入的误报。
统计检验以"图"为单位 (n = 70): 先把每张图 80 对的误差汇总成该图的 MAE, 多种子的配置再对
  种子取平均; 两配置逐图相减, 给出均值、bootstrap 95% 置信区间 (10000 次, 固定种子)、
  Wilcoxon 符号秩检验 p 值, 以及前者更好的图数。

输出 (都在本目录):
  final_eval\<条目>.npz         逐对指标 (可复算任何汇总)
  final_eval\eval_log.txt       每个条目的首次评测时间
  final_eval2_report.txt        汇总报告 (发给我; 新文件名, 不覆盖上一次的 final_eval_report.txt)
  final_eval2_summary.json      汇总数字 (plot_frontier2.py 读它画主图)

改动记录:
  v1 2026-11-29  由 eval_final.py 复制: 配置表改从 run_batch4 导入; PLAN / TESTS / 报告行加入
                 pmnet_x1_np 与 ours_x1f_d2/d4/d8/d16; 其余逐行相同。
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DB, FLOOR = 100.0, -147.0                  # 归一化值 v 对应 v*100 - 147 dB
TAUS_DB = (-127.0, -137.0)                 # 覆盖判读门限 (路径增益, dB); 第一个为主口径
ERR_DB = (3.0, 6.0, 10.0)                  # 误差尾部门限 (dB)
STRATA = ('o=0', 'o=1', 'o>=2', 'all')
STEPS = 36000

# 评测计划: (测试数据所用阶梯, 配置名, 检查点所在阶梯, 种子)
# 只用几何的运行不看低保真图, 检查点只有 L3 一份; 在 L2 上再评一次是为了算它相对 L2 输入的覆盖修复。
PLAN = [
    ('L2', 'ours_x1f', 'L2', [0, 1, 2]),
    ('L2', 'wnet_x1r', 'L2', [0, 1, 2]),
    ('L2', 'pmnet_x1r', 'L2', [0]),
    ('L2', 'ours_x1', 'L2', [0]),
    ('L2', 'wnet_x1', 'L2', [0]),
    ('L2', 'ours_x1f_np', 'L3', [0]),
    ('L2', 'wnet_x1_np', 'L3', [0]),
    ('L2', 'pmnet_x1_np', 'L3', [0]),
    ('L2', 'ours_x1f_d2', 'L2', [0]),
    ('L2', 'ours_x1f_d4', 'L2', [0]),
    ('L2', 'ours_x1f_d8', 'L2', [0]),
    ('L2', 'ours_x1f_d16', 'L2', [0]),
    ('L3', 'ours_x1f', 'L3', [0, 1, 2]),
    ('L3', 'wnet_x1r', 'L3', [0, 1, 2]),
    ('L3', 'pmnet_x1r', 'L3', [0]),
    ('L3', 'ours_x1', 'L3', [0]),
    ('L3', 'wnet_x1', 'L3', [0]),
    ('L3', 'ours_x1f_g4m', 'L3', [0]),
    ('L3', 'ours_x4', 'L3', [0]),
    ('L3', 'wnet_x4', 'L3', [0]),
    ('L3', 'ours_x1f_np', 'L3', [0]),
    ('L3', 'wnet_x1_np', 'L3', [0]),
    ('L3', 'pmnet_x1_np', 'L3', [0]),
]

# 逐图配对检验 (前者, 后者, 说明); 'identity' = 廉价仿真直接当预测
TESTS = {
    'L2': [('ours_x1f', 'identity', '精修 vs 廉价仿真本身 (IRT2HR)'),
           ('ours_x1f', 'ours_x1f_np', '精修 vs 只用几何 (ours)'),
           ('ours_x1f', 'pmnet_x1_np', '精修 vs 只用几何 (PMNet)'),
           ('ours_x1f', 'wnet_x1r', '主对比: ours vs WNet'),
           ('ours_x1f', 'pmnet_x1r', 'ours vs PMNet'),
           ('ours_x1', 'ours_x1f', '原则一: 原生图不进全分辨率支路'),
           ('wnet_x1', 'wnet_x1r', '原则二: WNet 去掉残差'),
           ('ours_x1f_d2', 'ours_x1f', '1/2 训练图 vs 全量'),
           ('ours_x1f_d4', 'ours_x1f', '1/4 训练图 vs 全量'),
           ('ours_x1f_d8', 'ours_x1f', '1/8 训练图 vs 全量'),
           ('ours_x1f_d16', 'ours_x1f', '1/16 训练图 vs 全量')],
    'L3': [('ours_x1f', 'identity', '精修 vs 廉价仿真本身 (旧 IRT2)'),
           ('ours_x1f', 'ours_x1f_np', '精修 vs 只用几何 (ours)'),
           ('ours_x1f', 'pmnet_x1_np', '精修 vs 只用几何 (PMNet)'),
           ('ours_x1f', 'wnet_x1r', '主对比: ours vs WNet'),
           ('ours_x1f', 'pmnet_x1r', 'ours vs PMNet'),
           ('ours_x1', 'ours_x1f', '原则一: 原生图不进全分辨率支路'),
           ('wnet_x1', 'wnet_x1r', '原则二: WNet 去掉残差'),
           ('ours_x1f_g4m', 'ours_x1f', '全分辨率支路几何抹到 4 m'),
           ('ours_x4', 'ours_x1f', '旧 x4 协议的代价 (ours)')],
}
# 跨阶梯 (同一批测试对、同一目标 IRT4HR): (阶梯, 配置, 阶梯, 配置, 说明)
CROSS = [('L3', 'ours_x1f', 'L2', 'identity', '旧 IRT2 + 精修 vs 直接跑 IRT2HR (前沿上的支配关系)'),
         ('L2', 'ours_x1f', 'L3', 'ours_x1f', 'IRT2HR + 精修 vs 旧 IRT2 + 精修')]


# ---------------------------------------------------------------------------- 指标 (纯 numpy)
def to_n(db):
    return (db - FLOOR) / DB


def pair_metrics(pred, hi, lo, street, occ):
    """pred, hi, lo: (B,H,W) float, 归一化 [0,1]; street: bool; occ: uint8 {0,1,2}
       返回 dict: S,Q,C (B,4); E (B,len(ERR_DB),4); COV (B,len(TAUS_DB),8)
       COV 各列: nT, nI, nP, n(T&~I), n(T&~I&P), n(~T&I), n(~T&P), n(T&~P)  (都限街道像素)"""
    B = pred.shape[0]
    e = np.abs(pred.astype(np.float64) - hi.astype(np.float64))
    S, Q, C = np.zeros((B, 4)), np.zeros((B, 4)), np.zeros((B, 4))
    E = np.zeros((B, len(ERR_DB), 4))
    for k in range(4):
        m = street if k == 3 else (street & (occ == k))
        S[:, k] = (e * m).reshape(B, -1).sum(1)
        Q[:, k] = (e * e * m).reshape(B, -1).sum(1)
        C[:, k] = m.reshape(B, -1).sum(1)
        for j, t in enumerate(ERR_DB):
            E[:, j, k] = ((e > t / DB) & m).reshape(B, -1).sum(1)
    COV = np.zeros((B, len(TAUS_DB), 8))
    eps = 1e-6
    for j, tdb in enumerate(TAUS_DB):
        t = to_n(tdb) - eps
        T, I, P = (hi >= t) & street, (lo >= t) & street, (pred >= t) & street
        nT, nI, nP = ~T & street, ~I & street, ~P & street
        cols = [T, I, P, T & nI, T & nI & P, nT & I, nT & P, T & nP]
        for c, m in enumerate(cols):
            COV[:, j, c] = m.reshape(B, -1).sum(1)
    return {'S': S, 'Q': Q, 'C': C, 'E': E, 'COV': COV}


def summ(M):
    """逐对指标 -> 汇总 (全部测试对)"""
    S, Q, C, E, COV = (M[k].sum(0) for k in ('S', 'Q', 'C', 'E', 'COV'))
    c = np.maximum(C, 1)
    out = {'mae': list(S / c * DB), 'rmse': list(np.sqrt(Q / c) * DB),
           'tail': {f'{int(t)}dB': list(E[j] / c * 100) for j, t in enumerate(ERR_DB)}, 'cov': {}}
    st = max(C[3], 1)
    for j, tdb in enumerate(TAUS_DB):
        nT, nI, nP, TnI, TnIP, nTI, nTP, TnP = COV[j]
        out['cov'][str(int(tdb))] = {
            'truth_cov_%': 100 * nT / st, 'input_miss_%': 100 * TnI / st,
            'repair_%': 100 * TnIP / max(TnI, 1), 'pred_miss_%': 100 * TnP / st,
            'input_false_%': 100 * nTI / st, 'pred_false_%': 100 * nTP / st,
            'input_wrong_%': 100 * (TnI + nTI) / st, 'pred_wrong_%': 100 * (TnP + nTP) / st}
    return out


def per_map(M, maps, k=3, kind='mae'):
    """逐图 MAE / RMSE (dB): 每张图把它所有测试对的和加起来再除"""
    um = np.unique(maps)
    v = np.zeros(len(um))
    for i, m in enumerate(um):
        sel = maps == m
        c = max(M['C'][sel, k].sum(), 1)
        v[i] = (M['S'][sel, k].sum() / c * DB) if kind == 'mae' else (np.sqrt(M['Q'][sel, k].sum() / c) * DB)
    return um, v


def wilcoxon_p(d):
    d = np.asarray(d, float)
    try:
        from scipy.stats import wilcoxon
        if np.allclose(d, 0):
            return 1.0
        return float(wilcoxon(d).pvalue)
    except Exception:                                 # 没有 scipy 或导入出错: 用正态近似
        pass
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    from math import erf, sqrt
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    a = np.abs(d)                                    # 并列取平均秩
    for v in np.unique(a):
        s = a == v
        if s.sum() > 1:
            r[s] = r[s].mean()
    w = r[d > 0].sum()
    mu, sd = n * (n + 1) / 4.0, np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w - mu) / max(sd, 1e-12)
    return float(2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2)))))


def boot_ci(d, B=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------------------------------------------------------------------------- 条目与评测
def entries(T, CFG, packed, code_dir, runs_dir):
    """列出所有条目: key -> dict(ladder, cfg, seed, run, rdir, ready)"""
    from run_batch4 import make_argv
    out = {}
    for lad in ('L2', 'L3'):
        out[f'identity@{lad}'] = dict(ladder=lad, cfg='identity', seed=0, run=None, rdir=None, ready=True)
    for lad, cfg, ck, seeds in PLAN:
        for sd in seeds:
            args = T.parse_args(make_argv(CFG[cfg], ck, STEPS, sd, packed, code_dir))
            rn = T.run_name(args)
            rdir = os.path.join(runs_dir, rn)
            ready = os.path.exists(os.path.join(rdir, 'summary.json')) and \
                os.path.exists(os.path.join(rdir, 'best.pth'))
            out[f'{rn}@{lad}'] = dict(ladder=lad, cfg=cfg, seed=sd, run=rn, rdir=rdir, ready=ready, args=args)
    return out


def evaluate_entry(T, data, ent, dev, bs=8):
    import torch
    if ent['cfg'] == 'identity':
        runner = T.SimpleRunner('identity')
    else:
        a = ent['args']
        runner = T.Runner(a.model, a.mode, a.res, dev, a.geo, a.prior)
        runner.net.load_state_dict(T.tload(os.path.join(ent['rdir'], 'best.pth'), dev))
    runner.eval()
    idx, occ = data.test_idx, data.occ_test
    n = len(idx)
    acc = None
    with torch.no_grad():
        for s in range(0, n, bs):
            e = min(s + bs, n)
            b = data.batch(idx[s:e], dev)
            pred = runner.predict(b).clamp(0, 1)[:, 0].float().cpu().numpy()
            hi = b['hi'][:, 0].cpu().numpy()
            lo = b['lo'][:, 0].cpu().numpy()
            street = b['street'][:, 0].cpu().numpy()
            m = pair_metrics(pred, hi, lo, street, np.array(occ[s:e]))
            if acc is None:
                acc = {k: np.zeros((n,) + v.shape[1:]) for k, v in m.items()}
            for k, v in m.items():
                acc[k][s:e] = v
    acc['idx'] = np.asarray(idx)
    acc['maps'] = np.asarray(data.pairs[idx, 0])
    del runner
    return acc


# ---------------------------------------------------------------------------- 报告
def write_report(ents, outdir):
    lines = []

    def W(s=''):
        print(s, flush=True)
        lines.append(s)

    res = {}
    for key, ent in ents.items():
        p = os.path.join(outdir, key + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            res[key] = {k: z[k] for k in z.files}
    groups = {}            # (ladder, cfg) -> [key, ...]
    for key, ent in ents.items():
        if key in res:
            groups.setdefault((ent['ladder'], ent['cfg']), []).append(key)
    summary = {'taus_db': list(TAUS_DB), 'err_db': list(ERR_DB), 'ladders': {}}

    def agg(lad, cfg):
        ks = groups.get((lad, cfg), [])
        if not ks:
            return None
        sm = [summ(res[k]) for k in ks]
        g = {'n_seeds': len(ks), 'keys': ks}
        for f in ('mae', 'rmse'):
            arr = np.array([s[f] for s in sm])
            g[f] = list(arr.mean(0))
            g[f + '_std'] = list(arr.std(0, ddof=1)) if len(ks) > 1 else [float('nan')] * 4
        g['tail'] = {t: list(np.mean([s['tail'][t] for s in sm], 0)) for t in sm[0]['tail']}
        g['cov'] = {t: {m: float(np.mean([s['cov'][t][m] for s in sm])) for m in sm[0]['cov'][t]}
                    for t in sm[0]['cov']}
        lat = []
        for k in ks:
            ent = ents[k]
            if ent['rdir']:
                try:
                    lat.append(json.load(open(os.path.join(ent['rdir'], 'summary.json'),
                                              encoding='utf-8'))['latency_ms'])
                except Exception:
                    pass
        g['latency_ms'] = float(np.median(lat)) if lat else None
        return g

    def mapvals(lad, cfg, k=3, kind='mae'):
        ks = groups.get((lad, cfg), [])
        if not ks:
            return None, None
        vs = []
        um = None
        for key in ks:
            um, v = per_map(res[key], res[key]['maps'], k, kind)
            vs.append(v)
        return um, np.mean(vs, 0)

    def fmt(g, f, k):
        m = g[f][k]
        s = g[f + '_std'][k]
        return f'{m:.3f}' + (f'±{s:.3f}' if s == s else '      ')

    W('=' * 118)
    W('最终测试集评估  (70 张图 x 80 个发射机 = 5600 对; 街道像素; dB)   生成于 ' + time.strftime('%Y-%m-%d %H:%M'))
    W('多种子配置写成 均值±标准差 (种子间样本标准差); 单种子只写数值。测试集结果不参与任何选模型或调参。')
    W('=' * 118)
    order = ['identity', 'ours_x1f_np', 'wnet_x1_np', 'pmnet_x1_np', 'ours_x1f', 'wnet_x1r', 'pmnet_x1r',
             'ours_x1', 'wnet_x1', 'ours_x1f_g4m', 'ours_x4', 'wnet_x4',
             'ours_x1f_d2', 'ours_x1f_d4', 'ours_x1f_d8', 'ours_x1f_d16']
    names = {'identity': '廉价仿真本身', 'ours_x1f_np': '只用几何 ours', 'wnet_x1_np': '只用几何 WNet',
             'ours_x1f': '精修 ours (x1f)', 'wnet_x1r': 'WNet (x1r)', 'pmnet_x1r': 'PMNet (x1r)',
             'ours_x1': '消融 ours x1', 'wnet_x1': '消融 WNet x1', 'ours_x1f_g4m': '消融 几何 4 m',
             'ours_x4': '旧协议 ours x4', 'wnet_x4': '旧协议 WNet x4',
             'pmnet_x1_np': '只用几何 PMNet', 'ours_x1f_d2': '精修 1/2 训练图',
             'ours_x1f_d4': '精修 1/4 训练图', 'ours_x1f_d8': '精修 1/8 训练图',
             'ours_x1f_d16': '精修 1/16 训练图'}
    tau0 = str(int(TAUS_DB[0]))
    for lad, title in (('L2', 'L2 阶梯 (主线): IRT2HR -> IRT4HR'), ('L3', 'L3 阶梯: 旧 IRT2 -> IRT4HR')):
        summary['ladders'][lad] = {}
        W(f'\n### {title}')
        W(f"{'配置':<16}{'种子':>4}{'全局MAE':>14}{'全局RMSE':>14}{'o=0':>14}{'o=1':>14}{'o>=2':>14}"
          f"{'RMSE o>=2':>14}{'去零线%':>8}")
        gid = agg(lad, 'identity')
        for cfg in order:
            g = agg(lad, cfg)
            if not g:
                continue
            summary['ladders'][lad][cfg] = g
            red = 100 * (1 - g['mae'][3] / gid['mae'][3]) if gid else float('nan')
            W(f"{names[cfg]:<16}{g['n_seeds']:>4}{fmt(g, 'mae', 3):>14}{fmt(g, 'rmse', 3):>14}"
              f"{fmt(g, 'mae', 0):>14}{fmt(g, 'mae', 1):>14}{fmt(g, 'mae', 2):>14}{fmt(g, 'rmse', 2):>14}"
              f"{red:>8.1f}")
        W(f'\n  误差尾部 (|误差| 超过门限的街道像素占比 %; 全部 / o>=2):')
        W(f"  {'配置':<16}{'>3dB':>14}{'>6dB':>14}{'>10dB':>14}")
        for cfg in order:
            g = summary['ladders'][lad].get(cfg)
            if g:
                W(f"  {names[cfg]:<16}" + ''.join(f"{g['tail'][t][3]:>7.2f} /{g['tail'][t][2]:>5.2f}"
                                                  for t in ('3dB', '6dB', '10dB')))
        for tdb in TAUS_DB:
            t = str(int(tdb))
            W(f'\n  覆盖判读 (门限 {t} dB{"，主口径" if t == tau0 else ""}; 占街道像素 %; 修复率 = 输入漏判中被预测判回"有覆盖"的比例):')
            W(f"  {'配置':<16}{'真值覆盖':>9}{'输入漏判':>9}{'修复率':>8}{'预测漏判':>9}{'输入误报':>9}"
              f"{'预测误报':>9}{'输入总错':>9}{'预测总错':>9}")
            for cfg in order:
                g = summary['ladders'][lad].get(cfg)
                if g:
                    c = g['cov'][t]
                    W(f"  {names[cfg]:<16}{c['truth_cov_%']:>9.2f}{c['input_miss_%']:>9.2f}{c['repair_%']:>8.1f}"
                      f"{c['pred_miss_%']:>9.2f}{c['input_false_%']:>9.2f}{c['pred_false_%']:>9.2f}"
                      f"{c['input_wrong_%']:>9.2f}{c['pred_wrong_%']:>9.2f}")

        W(f'\n  逐图配对检验 (n = 图数; 差 = 前者 - 后者, 负数 = 前者更好; CI 为 bootstrap 95%; p 为 Wilcoxon 双侧):')
        for x, y, label in TESTS[lad]:
            for k, kn in ((3, '全局 MAE'), (2, 'o>=2 MAE')):
                ux, vx = mapvals(lad, x, k)
                uy, vy = mapvals(lad, y, k)
                if vx is None or vy is None:
                    if k == 3:
                        W(f'   {label}: (缺结果, 跳过)')
                    continue
                assert np.array_equal(ux, uy)
                d = vx - vy
                lo_, hi_ = boot_ci(d)
                W(f"   {label:<34} {kn:<9} 均差 {d.mean():+.3f}  [{lo_:+.3f}, {hi_:+.3f}]  "
                  f"p={wilcoxon_p(d):.2g}  前者更好的图 {int((d < 0).sum())}/{len(d)}")
    W('\n### 跨阶梯 (同一批测试对、同一目标):')
    for la, ca, lb, cb, label in CROSS:
        for k, kn in ((3, '全局 MAE'), (2, 'o>=2 MAE')):
            ux, vx = mapvals(la, ca, k)
            uy, vy = mapvals(lb, cb, k)
            if vx is None or vy is None:
                if k == 3:
                    W(f'   {label}: (缺结果, 跳过)')
                continue
            d = vx - vy
            lo_, hi_ = boot_ci(d)
            W(f"   {label:<40} {kn:<9} 均差 {d.mean():+.3f}  [{lo_:+.3f}, {hi_:+.3f}]  "
              f"p={wilcoxon_p(d):.2g}  前者更好的图 {int((d < 0).sum())}/{len(d)}")
    missing = [k for k, e in ents.items() if k not in res]
    if missing:
        W('\n尚未评测的条目 (未训练完, 或还没运行评测):')
        for k in missing:
            W('   ' + k + ('' if ents[k]['ready'] else '   (检查点不存在)'))
    with open(os.path.join(HERE, 'final_eval2_report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(HERE, 'final_eval2_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=float)
    print('\n已写入 final_eval2_report.txt 和 final_eval2_summary.json')


# ---------------------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--code_dir', default=None)
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--report_only', action='store_true')
    ap.add_argument('--force', action='store_true', help='重评已有结果 (不要用)')
    a = ap.parse_args()
    try:
        import train_unified3 as T
    except ModuleNotFoundError as ex:
        if getattr(ex, 'name', '') == 'train_unified3':
            sys.exit('找不到 train_unified3.py: 请把它和本脚本放在同一个文件夹 ' + HERE)
        raise
    from run_batch4 import CFG
    if a.code_dir is None:
        a.code_dir = T.CODE_DIR
    runs_dir = os.path.join(HERE, 'runs')
    outdir = os.path.join(HERE, 'final_eval')
    os.makedirs(outdir, exist_ok=True)
    ents = entries(T, CFG, a.packed, a.code_dir, runs_dir)

    todo = [k for k, e in ents.items() if e['ready'] and
            (a.force or not os.path.exists(os.path.join(outdir, k + '.npz')))]
    print('=' * 78)
    print(f"eval_final  {time.strftime('%Y-%m-%d %H:%M')}   条目 {len(ents)} 个: "
          f"已评 {sum(os.path.exists(os.path.join(outdir, k + '.npz')) for k in ents)}, "
          f"待评 {len(todo)}, 检查点缺失 {sum(not e['ready'] for e in ents.values())}")
    print('=' * 78)
    for k, e in ents.items():
        st = '已评' if os.path.exists(os.path.join(outdir, k + '.npz')) else ('待评' if e['ready'] else '缺检查点')
        print(f'   [{st}] {k}')
    if a.dry_run:
        print('\n(--dry_run: 没有碰测试集)')
        return
    if not a.report_only and todo:
        import torch
        if a.force:
            print('\n!! --force: 将重评已有结果。测试集按约定只评一次, 确认这是你要的。')
        add = getattr(T, 'add_code_dir', None)
        if add:
            add(a.code_dir)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        logf = open(os.path.join(outdir, 'eval_log.txt'), 'a', encoding='utf-8')
        for lad in ('L2', 'L3'):
            ks = [k for k in todo if ents[k]['ladder'] == lad]
            if not ks:
                continue
            data = T.Packed(a.packed, lad)
            for k in ks:
                t0 = time.time()
                print(f'\n[测试集] {k} ...', flush=True)
                acc = evaluate_entry(T, data, ents[k], dev)
                np.savez_compressed(os.path.join(outdir, k + '.npz'), **acc)
                sm = summ(acc)
                msg = (f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {k}  全局 MAE {sm['mae'][3]:.3f}  "
                       f"o>=2 {sm['mae'][2]:.3f}  用时 {time.time() - t0:.0f} s")
                print('   ' + msg, flush=True)
                logf.write(msg + '\n'); logf.flush()
                if dev == 'cuda':
                    torch.cuda.empty_cache()
            del data
        logf.close()
    write_report(ents, outdir)


if __name__ == '__main__':
    main()
