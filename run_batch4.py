# -*- coding: utf-8 -*-
r"""
run_batch4.py  —— 批量训练驱动 第 4 版 (新文件; run_batch.py ~ run_batch3.py 保留不动)
=====================================================================
放到:  D:\paper2\code_working\mycode20261126\run_batch4.py
需要:  train_unified3.py (放在同一目录; 原来的 train_unified.py 等旧文件都不用动、不用备份)。
运行 (PowerShell):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe run_batch4.py --preset stage13

所有输出都在本目录:  runs\<运行名>\   batch_<预设>_report.txt   batch_<预设>_curves.png
数据只从 --packed (默认 E:\data\packed) 读取, 不往那里写任何东西。

与 run_batch3.py 的关系: 代码相同, 只增加: (1) 配置表里的 pmnet_x1_np 与 ours_x1f_d2/d4/d8/d16;
(2) make_argv 传 --data_div; (3) 预设 stage13 / stage14; (4) 报告里的"数据效率与回本点"一节。
stage6 ~ stage12 原样保留。

新增预设 (都在 36000 步、只用验证子集, 不碰测试集):
  stage13  L3  pmnet_x1_np                    只用几何的 PMNet (与阶梯无关)      约 1.6 小时
  stage14  L2  ours_x1f_d8, d16, d4, d2       数据效率曲线 (1/k 训练图, 嵌套)     约 4.8 小时
返回给我:  batch_<预设>_report.txt 和 batch_<预设>_curves.png  (冒烟报错则发终端最后 30 行)

改动记录:
  v1 2026-11-29  由 run_batch3.py 复制, 新增上述内容。
"""
import os, sys, time, json, gc, glob, argparse, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# ---------------------------------------------------------------------------- 配置登记
CFG = {
    'ours_x1f':     dict(model='ours',  mode='x1f', res=False),
    'ours_x1':      dict(model='ours',  mode='x1',  res=False),
    'ours_x4':      dict(model='ours',  mode='x4',  res=False),
    'ours_x1f_g4m': dict(model='ours',  mode='x1f', res=False, geo='4m'),
    'ours_x1f_np':  dict(model='ours',  mode='x1f', res=False, prior='off'),
    'wnet_x1r':     dict(model='wnet',  mode='x1',  res=True),
    'wnet_x1':      dict(model='wnet',  mode='x1',  res=False),
    'wnet_x4':      dict(model='wnet',  mode='x4',  res=False),
    'wnet_x1_np':   dict(model='wnet',  mode='x1',  res=False, prior='off'),
    'pmnet_x1r':    dict(model='pmnet', mode='x1',  res=True),
    'pmnet_x1_np':  dict(model='pmnet', mode='x1',  res=False, prior='off'),
    'ours_x1f_d2':  dict(model='ours',  mode='x1f', res=False, data_div=2),
    'ours_x1f_d4':  dict(model='ours',  mode='x1f', res=False, data_div=4),
    'ours_x1f_d8':  dict(model='ours',  mode='x1f', res=False, data_div=8),
    'ours_x1f_d16': dict(model='ours',  mode='x1f', res=False, data_div=16),
}
# WinProp 实测 (补充指令 2 号), 每个发射机的秒数, 预处理已按每图 80 个发射机分摊; 网络推理约 0.0095 s
WINPROP_T = {'A': dict(t2=3.967 + 5.8 / 80, t4=33.378 + 5.8 / 80),
             'B': dict(t2=6.494 + 9.1 / 80, t4=154.29 + 9.1 / 80)}
T_NET = 0.0095
NP_NOTE = '只用几何的运行不看低保真图、目标相同, 结果与阶梯无关, 这里直接引用 L3 的那一次'

PRESETS = {
    'stage6': dict(
        title='L3 阶梯, 36000 步: 只用几何的 WNet + 两个设计原则在充分训练下的价值',
        ladder='L3', steps=36000,
        train=['wnet_x1_np', 'ours_x1', 'wnet_x1'], train_seeds=[0],
        show=['ours_x1f', 'wnet_x1r', 'ours_x1', 'wnet_x1', 'ours_x1f_g4m',
              'ours_x1f_np', 'wnet_x1_np'], show_seeds=[0],
        gaps=[('wnet_x1_np', 'ours_x1f_np', '只用几何: WNet - ours (谁是更强的几何直推)'),
              ('ours_x1f', 'wnet_x1_np', '精修 x1f - 只用几何的 WNet'),
              ('ours_x1f', 'ours_x1f_np', '精修 x1f - 只用几何的 ours'),
              ('ours_x1', 'ours_x1f', '原则一: 原生图不进全分辨率支路的代价 (x1 - x1f)'),
              ('wnet_x1', 'wnet_x1r', '原则二: WNet 去掉残差的代价 (x1 - x1r)'),
              ('ours_x1f_g4m', 'ours_x1f', '全分辨率支路几何抹到 4 m 的代价 (参照)'),
              ('ours_x1f', 'wnet_x1r', '主对比 ours_x1f - wnet_x1r (参照)')],
        trends=[('ours_x1', 'ours_x1f'), ('wnet_x1', 'wnet_x1r'), ('wnet_x1_np', 'ours_x1f')],
        frontier=dict(np=['ours_x1f_np', 'wnet_x1_np'], main='ours_x1f'),
        compare12k=True),
    'stage7': dict(
        title='L2 阶梯 (IRT2HR -> IRT4HR), 36000 步: 小差距阶梯上的精修',
        ladder='L2', steps=36000,
        train=['ours_x1f', 'wnet_x1r'], train_seeds=[0],
        show=['ours_x1f', 'wnet_x1r', ('ours_x1f_np', 'L3'), ('wnet_x1_np', 'L3')],
        show_seeds=[0],
        gaps=[('ours_x1f', 'wnet_x1r', '主对比 ours_x1f - wnet_x1r (L2)')],
        trends=[('wnet_x1r', 'ours_x1f')],
        frontier=dict(np=[('ours_x1f_np', 'L3'), ('wnet_x1_np', 'L3')], main='ours_x1f'),
        cross_ladder=dict(other='L3', names=['ours_x1f', 'wnet_x1r']),
        note=NP_NOTE, compare12k=False),
    'stage8': dict(
        title='L3 阶梯, 36000 步: 主对比补种子 1、2 (种子 0 来自第 5 批)',
        ladder='L3', steps=36000,
        train=['ours_x1f', 'wnet_x1r'], train_seeds=[1, 2],
        show=['ours_x1f', 'wnet_x1r'], show_seeds=[0, 1, 2],
        gaps=[('ours_x1f', 'wnet_x1r', '主对比 ours_x1f - wnet_x1r')],
        trends=[], compare12k=False),
    'stage9': dict(
        title='L3 阶梯, 36000 步: 第三个骨架 PMNet + 旧 x4 协议在充分训练下的代价',
        ladder='L3', steps=36000,
        train=['pmnet_x1r', 'ours_x4', 'wnet_x4'], train_seeds=[0],
        show=['ours_x1f', 'wnet_x1r', 'pmnet_x1r', 'ours_x1', 'wnet_x1', 'ours_x4', 'wnet_x4'],
        show_seeds=[0],
        gaps=[('pmnet_x1r', 'ours_x1f', 'PMNet x1r - ours_x1f'),
              ('pmnet_x1r', 'wnet_x1r', 'PMNet x1r - WNet x1r'),
              ('ours_x4', 'wnet_x4', '旧协议下 ours - WNet (对照新协议的主对比)'),
              ('ours_x4', 'ours_x1f', 'ours: 旧 x4 协议的代价 (x4 - x1f)'),
              ('wnet_x4', 'wnet_x1r', 'WNet: 旧 x4 协议的代价 (x4 - x1r)')],
        trends=[('pmnet_x1r', 'ours_x1f')], compare12k=True),
    'stage10': dict(
        title='L2 阶梯, 36000 步: 主对比补种子 1、2 (种子 0 来自第 7 批)',
        ladder='L2', steps=36000,
        train=['ours_x1f', 'wnet_x1r'], train_seeds=[1, 2],
        show=['ours_x1f', 'wnet_x1r'], show_seeds=[0, 1, 2],
        gaps=[('ours_x1f', 'wnet_x1r', '主对比 ours_x1f - wnet_x1r (L2)')],
        trends=[], compare12k=False),
    'stage11': dict(
        title='L2 阶梯, 36000 步: 两个设计原则在主线阶梯上是否成立',
        ladder='L2', steps=36000,
        train=['ours_x1', 'wnet_x1'], train_seeds=[0],
        show=['ours_x1f', 'wnet_x1r', 'ours_x1', 'wnet_x1', ('ours_x1f_np', 'L3'), ('wnet_x1_np', 'L3')],
        show_seeds=[0],
        gaps=[('ours_x1', 'ours_x1f', '原则一 (L2): 原生图不进全分辨率支路的代价 (x1 - x1f)'),
              ('wnet_x1', 'wnet_x1r', '原则二 (L2): WNet 去掉残差的代价 (x1 - x1r)'),
              ('ours_x1f', 'wnet_x1r', '主对比 ours_x1f - wnet_x1r (参照)')],
        trends=[('ours_x1', 'ours_x1f'), ('wnet_x1', 'wnet_x1r')],
        frontier=dict(np=[('ours_x1f_np', 'L3'), ('wnet_x1_np', 'L3')], main='ours_x1f'),
        cross_ladder=dict(other='L3', names=['ours_x1f', 'wnet_x1r', 'ours_x1', 'wnet_x1']),
        note=NP_NOTE, compare12k=False),
    'stage12': dict(
        title='L2 阶梯, 36000 步: 第三个骨架 PMNet',
        ladder='L2', steps=36000,
        train=['pmnet_x1r'], train_seeds=[0],
        show=['ours_x1f', 'wnet_x1r', 'pmnet_x1r'], show_seeds=[0],
        gaps=[('pmnet_x1r', 'ours_x1f', 'PMNet x1r - ours_x1f (L2)'),
              ('pmnet_x1r', 'wnet_x1r', 'PMNet x1r - WNet x1r (L2)')],
        trends=[('pmnet_x1r', 'ours_x1f')], compare12k=False),
    'stage13': dict(
        title='L3 阶梯, 36000 步: 只用几何的 PMNet (更强的几何直推参照点; 结果与阶梯无关)',
        ladder='L3', steps=36000,
        train=['pmnet_x1_np'], train_seeds=[0],
        show=['ours_x1f', 'ours_x1f_np', 'wnet_x1_np', 'pmnet_x1_np'], show_seeds=[0],
        gaps=[('pmnet_x1_np', 'ours_x1f_np', '只用几何: PMNet - ours'),
              ('pmnet_x1_np', 'wnet_x1_np', '只用几何: PMNet - WNet'),
              ('ours_x1f', 'pmnet_x1_np', '精修 x1f (L3) - 只用几何的 PMNet')],
        trends=[('pmnet_x1_np', 'ours_x1f_np')],
        frontier=dict(np=['ours_x1f_np', 'wnet_x1_np', 'pmnet_x1_np'], main='ours_x1f'),
        compare12k=False),
    'stage14': dict(
        title='L2 阶梯, 36000 步: 数据效率曲线 (只用 1/k 的训练图, 子集嵌套)',
        ladder='L2', steps=36000,
        train=['ours_x1f_d8', 'ours_x1f_d16', 'ours_x1f_d4', 'ours_x1f_d2'], train_seeds=[0],
        show=['ours_x1f', 'ours_x1f_d2', 'ours_x1f_d4', 'ours_x1f_d8', 'ours_x1f_d16',
              ('ours_x1f_np', 'L3'), ('wnet_x1_np', 'L3'), ('pmnet_x1_np', 'L3')], show_seeds=[0],
        gaps=[('ours_x1f_d2', 'ours_x1f', '1/2 训练图 - 全量'),
              ('ours_x1f_d4', 'ours_x1f', '1/4 训练图 - 全量'),
              ('ours_x1f_d8', 'ours_x1f', '1/8 训练图 - 全量'),
              ('ours_x1f_d16', 'ours_x1f', '1/16 训练图 - 全量')],
        trends=[('ours_x1f_d8', 'ours_x1f'), ('ours_x1f_d16', 'ours_x1f')],
        frontier=dict(np=[('ours_x1f_np', 'L3'), ('wnet_x1_np', 'L3'), ('pmnet_x1_np', 'L3')],
                      main='ours_x1f'),
        efficiency=dict(full='ours_x1f', subs=[('ours_x1f_d2', 2), ('ours_x1f_d4', 4),
                                              ('ours_x1f_d8', 8), ('ours_x1f_d16', 16)]),
        note=NP_NOTE, compare12k=False),
}

STRATA_IDX = {'all': 3, 'o0': 0, 'o1': 1, 'o2': 2}


# ---------------------------------------------------------------------------- 小工具
def ref_of(item, P):
    """show 列表里的条目 -> (配置名, 阶梯)"""
    return (item[0], item[1]) if isinstance(item, tuple) else (item, P['ladder'])


def make_argv(cfg, ladder, steps, seed, packed, code_dir, smoke=False):
    argv = ['--ladder', ladder, '--model', cfg['model'], '--mode', cfg['mode'],
            '--steps', str(steps), '--seed', str(seed), '--packed', packed, '--code_dir', code_dir,
            '--geo', cfg.get('geo', 'full'), '--prior', cfg.get('prior', 'on')]
    if cfg['res']:
        argv.append('--res')
    if cfg.get('data_div', 1) > 1:
        argv += ['--data_div', str(cfg['data_div'])]
    if smoke:
        argv.append('--smoke')
    return argv


def parse(T, name, ladder, steps, seed, a, smoke=False):
    return T.parse_args(make_argv(CFG[name], ladder, steps, seed, a.packed, a.code_dir, smoke))


def load_summary(T, name, ladder, steps, seed, a):
    try:
        args = parse(T, name, ladder, steps, seed, a)
    except SystemExit:
        return None
    p = os.path.join(args.runs_dir, T.run_name(args), 'summary.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def mae_at(hist, steps, frac):
    if not hist:
        return float('nan')
    return min(hist, key=lambda h: abs(h['step'] - frac * steps))['mae']


def measured_ms_per_step(runs_dir):
    """从已完成运行的 summary.json 读实测训练速度 (不含验证), 按模型类型取中位数"""
    sp = {}
    for p in glob.glob(os.path.join(runs_dir, '*', 'summary.json')):
        if os.path.basename(os.path.dirname(p)).startswith('_smoke_'):
            continue
        try:
            s = json.load(open(p, encoding='utf-8'))
            if s.get('steps', 0) >= 6000 and s.get('train_min', 0) > 0:
                sp.setdefault(s['model'], []).append(s['train_min'] * 60000.0 / s['steps'])
        except Exception:
            pass
    return {k: sorted(v)[len(v) // 2] for k, v in sp.items()}


def mean_std(xs):
    n = len(xs)
    if n == 0:
        return float('nan'), float('nan')
    m = sum(xs) / n
    if n == 1:
        return m, float('nan')
    return m, (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


# ---------------------------------------------------------------------------- 报告
def write_report(T, preset, P, a, t_all=None):
    lines = []

    def W(s=''):
        print(s, flush=True)
        lines.append(s)

    multi = len(P['show_seeds']) > 1
    new_set = {(n, P['ladder'], sd) for n in P['train'] for sd in P['train_seeds']}

    # ---- 收集
    rows = []          # (标签, 配置名, 阶梯, 种子, summary)
    for item in P['show']:
        n, lad = ref_of(item, P)
        for sd in P['show_seeds']:
            s = load_summary(T, n, lad, P['steps'], sd, a)
            lab = n + (f'@{lad}' if lad != P['ladder'] else '') + (f'_s{sd}' if multi else '')
            rows.append((lab, n, lad, sd, s))
    got = {(n, lad, sd): s for _, n, lad, sd, s in rows if s}

    def S(n, lad=None, sd=0):
        return got.get((n, lad or P['ladder'], sd))

    W('=' * 112)
    W(f"汇总  preset={preset}  ({P['title']})")
    W(f"      ladder={P['ladder']}  steps={P['steps']}  验证子集 560 对, 街道像素, dB")
    W('=' * 112)
    own = [s for (n, lad, sd), s in got.items() if lad == P['ladder']]
    if not own:
        W('本阶梯还没有完成的运行.')
        return lines
    zero = own[0]['val_identity']
    W(f"零线 (本阶梯廉价仿真直接当预测)  {T.fmt_sm(zero)}")
    W(f"bicubic x4                         {T.fmt_sm(own[0]['val_bicubic4'])}")
    if P.get('note'):
        W(f"注: {P['note']}")
    W('')
    W("去零线% = 1 - 全局MAE / 本阶梯零线全局MAE;   @25% 等 = 训练到该进度时的验证全局 MAE;   * = 本批新训练")
    W(f"{'运行':<20}{'':2}{'参数M':>7}{'分钟':>6}{'最优步':>7}{'MAE':>8}{'RMSE':>8}{'o=0':>7}{'o=1':>7}"
      f"{'o>=2':>7}{'RMSEo2':>8}{'去零线%':>8}{'@25%':>7}{'@50%':>7}{'@75%':>7}{'ms/图':>7}")
    for lab, n, lad, sd, s in rows:
        star = '*' if (n, lad, sd) in new_set else ''
        if not s:
            W(f"{lab:<20}{star:2}   (尚未完成)")
            continue
        v = s['val_best']
        red = 100.0 * (1 - v['mae'][3] / zero['mae'][3])
        W(f"{lab:<20}{star:2}{s['params_M']:>7.2f}{s['train_min']:>6.0f}{s['best_step']:>7d}"
          f"{v['mae'][3]:>8.3f}{v['rmse'][3]:>8.3f}{v['mae'][0]:>7.3f}{v['mae'][1]:>7.3f}{v['mae'][2]:>7.3f}"
          f"{v['rmse'][2]:>8.3f}{red:>8.1f}{mae_at(s['hist'], s['steps'], .25):>7.3f}"
          f"{mae_at(s['hist'], s['steps'], .5):>7.3f}{mae_at(s['hist'], s['steps'], .75):>7.3f}"
          f"{s['latency_ms']:>7.1f}")

    # ---- 三方对照: 廉价仿真 / 只用几何 / 精修
    fr = P.get('frontier')
    if fr:
        nps = []
        for it in fr['np']:
            n, lad = ref_of(it, P)
            s = S(n, lad)
            if s:
                nps.append((n + (f'@{lad}' if lad != P['ladder'] else ''), s))
        m = S(fr['main'])
        if nps and m:
            bn, bs = min(nps, key=lambda x: x[1]['val_best']['mae'][3])
            vb, vm = bs['val_best'], m['val_best']
            W('\n三方对照 (MAE, dB; 只用几何取两者中较好的: ' + bn + ')')
            W(f"   {'':<10}{'廉价仿真本身':>14}{'只用几何':>12}{'精修 ' + fr['main']:>16}"
              f"{'精修比只用几何好':>18}{'精修比廉价仿真好':>18}")
            for k, nm in ((0, 'o=0'), (1, 'o=1'), (2, 'o>=2'), (3, '全局')):
                z, g, r = zero['mae'][k], vb['mae'][k], vm['mae'][k]
                W(f"   {nm:<10}{z:>14.3f}{g:>12.3f}{r:>16.3f}"
                  f"{g - r:>10.3f} ({100 * (g - r) / g:4.1f}%){z - r:>10.3f} ({100 * (z - r) / z:4.1f}%)")
            zr, gr, rr = zero['rmse'][2], vb['rmse'][2], vm['rmse'][2]
            W(f"   {'RMSE o>=2':<10}{zr:>14.3f}{gr:>12.3f}{rr:>16.3f}"
              f"{gr - rr:>10.3f} ({100 * (gr - rr) / gr:4.1f}%){zr - rr:>10.3f} ({100 * (zr - rr) / zr:4.1f}%)")
            if len(nps) > 1:
                W('   只用几何的各个运行 (全局 MAE): ' +
                  ',  '.join(f"{nn} {ss['val_best']['mae'][3]:.3f}" for nn, ss in nps))

    # ---- 数据效率与回本点
    ef = P.get('efficiency')
    if ef:
        full = S(ef['full'])
        rows_e = [(1, full)] + [(k, S(n)) for n, k in ef['subs']]
        W('\n数据效率与回本点 (验证子集; 保留收益% = (零线 - 该配置) / (零线 - 全量), 全局 MAE 口径)')
        W('   回本点 N* = 训练对数 x (t_IRT4HR + t_IRT2HR) / (t_IRT4HR - t_IRT2HR - t_网络),')
        W('   即生成训练标签花的射线追踪时间, 要靠精修多少张新图 (每张一个发射机) 才省得回来;')
        W('   t 取 WinProp 实测 (A 中等 / B 复杂场景), 预处理按每图 80 个发射机分摊。')
        W(f"   {'训练图比例':<10}{'训练对数':>9}{'全局MAE':>9}{'多层MAE':>9}{'保留收益%':>10}{'N* (A)':>10}{'N* (B)':>10}")
        for k, s_ in rows_e:
            if not s_:
                W(f"   1/{k:<8}   (尚未完成)")
                continue
            v = s_['val_best']
            ntr = s_.get('n_train_pairs') or (44880 if k == 1 else None)
            keep = 100 * (zero['mae'][3] - v['mae'][3]) / (zero['mae'][3] - full['val_best']['mae'][3]) if full else float('nan')
            ns = []
            for sc in ('A', 'B'):
                t = WINPROP_T[sc]
                ns.append(ntr * (t['t4'] + t['t2']) / (t['t4'] - t['t2'] - T_NET) if ntr else float('nan'))
            frac = '全量' if k == 1 else f'1/{k}'
            W(f"   {frac:<10}{(ntr or 0):>9d}{v['mae'][3]:>9.3f}{v['mae'][2]:>9.3f}{keep:>10.1f}{ns[0]:>10.0f}{ns[1]:>10.0f}")

    # ---- 与 12000 步试点相比
    if P.get('compare12k'):
        out = []
        for lab, n, lad, sd, s in rows:
            if not s:
                continue
            s12 = load_summary(T, n, lad, 12000, sd, a)
            if s12:
                b, v = s12['val_best'], s['val_best']
                out.append(f"   {lab:<20} 12k MAE {b['mae'][3]:.3f} -> {v['mae'][3]:.3f} "
                           f"({v['mae'][3] - b['mae'][3]:+.3f});  o>=2 {b['mae'][2]:.3f} -> "
                           f"{v['mae'][2]:.3f} ({v['mae'][2] - b['mae'][2]:+.3f})")
        if out:
            W('\n与 12000 步试点相比 (负数 = 长训练更好):')
            for o in out:
                W(o)

    # ---- 关键差值
    def diff_line(sx, sy):
        vx, vy = sx['val_best'], sy['val_best']
        d = vx['mae'][3] - vy['mae'][3]
        return (f"MAE {d:+.3f} ({100 * d / vy['mae'][3]:+5.1f}%)  RMSE {vx['rmse'][3] - vy['rmse'][3]:+.3f}  "
                f"o=0 {vx['mae'][0] - vy['mae'][0]:+.3f}  o=1 {vx['mae'][1] - vy['mae'][1]:+.3f}  "
                f"o>=2 {vx['mae'][2] - vy['mae'][2]:+.3f}  RMSE o>=2 {vx['rmse'][2] - vy['rmse'][2]:+.3f}")

    W('\n关键差值 (前者减后者, 负数 = 前者更好; 括号内为相对后者的百分比):')
    for x, y, label in P['gaps']:
        for sd in P['show_seeds']:
            sx, sy = S(x, sd=sd), S(y, sd=sd)
            if x.endswith('_np') and not sx:
                sx = S(x, 'L3', sd)
            if y.endswith('_np') and not sy:
                sy = S(y, 'L3', sd)
            tag = f' [s{sd}]' if multi else ''
            if sx and sy:
                W(f"   {label + tag}")
                W(f"      {diff_line(sx, sy)}")
            else:
                W(f"   {label + tag}:  (缺运行, 暂不能算)")
        if multi:
            ds = {k: [] for k in ('all', 'o1', 'o2', 'rmse')}
            for sd in P['show_seeds']:
                sx, sy = S(x, sd=sd), S(y, sd=sd)
                if sx and sy:
                    vx, vy = sx['val_best'], sy['val_best']
                    ds['all'].append(vx['mae'][3] - vy['mae'][3])
                    ds['o1'].append(vx['mae'][1] - vy['mae'][1])
                    ds['o2'].append(vx['mae'][2] - vy['mae'][2])
                    ds['rmse'].append(vx['rmse'][3] - vy['rmse'][3])
            if ds['all']:
                txt = '  '.join(f"{nm} {mean_std(ds[k])[0]:+.3f}±{mean_std(ds[k])[1]:.3f}"
                                for k, nm in (('all', 'MAE'), ('rmse', 'RMSE'), ('o1', 'o=1'), ('o2', 'o>=2')))
                neg = sum(1 for d in ds['all'] if d < 0)
                W(f"   {label} 跨 {len(ds['all'])} 个种子 (均值±标准差):  {txt}")
                W(f"      全局 MAE 差为负 (前者更好) 的种子数: {neg}/{len(ds['all'])}")

    # ---- 多种子: 每个配置的均值±标准差
    if multi:
        W('\n各配置跨种子 均值±标准差 (样本标准差, n-1):')
        for item in P['show']:
            n, lad = ref_of(item, P)
            ss = [got[(n, lad, sd)] for sd in P['show_seeds'] if (n, lad, sd) in got]
            if not ss:
                continue
            cols = []
            for nm, f in (('MAE', lambda v: v['mae'][3]), ('RMSE', lambda v: v['rmse'][3]),
                          ('o=0', lambda v: v['mae'][0]), ('o=1', lambda v: v['mae'][1]),
                          ('o>=2', lambda v: v['mae'][2]), ('RMSEo2', lambda v: v['rmse'][2])):
                m_, s_ = mean_std([f(s['val_best']) for s in ss])
                cols.append(f"{nm} {m_:.3f}±{s_:.3f}")
            W(f"   {n:<14} (n={len(ss)})  " + '  '.join(cols))

    # ---- 跨阶梯对照
    cl = P.get('cross_ladder')
    if cl:
        W(f"\n两条阶梯对照 (各自的零线; 去零线% 同上):")
        W(f"   {'运行':<12}{'阶梯':>6}{'零线MAE':>10}{'模型MAE':>10}{'去零线%':>9}{'零线o>=2':>10}{'模型o>=2':>10}")
        for n in cl['names']:
            for lad in (P['ladder'], cl['other']):
                s = load_summary(T, n, lad, P['steps'], 0, a)
                if s:
                    z, v = s['val_identity'], s['val_best']
                    W(f"   {n:<12}{lad:>6}{z['mae'][3]:>10.3f}{v['mae'][3]:>10.3f}"
                      f"{100 * (1 - v['mae'][3] / z['mae'][3]):>9.1f}{z['mae'][2]:>10.3f}{v['mae'][2]:>10.3f}")

    # ---- 差值走势
    if P.get('trends'):
        W('\n差值的走势 (前者减后者的全局验证 MAE, 每 1/8 训练进度一个点; 正数 = 后者领先):')
        st = P['steps']
        for x, y in P['trends']:
            sx, sy = S(x), S(y)
            if x.endswith('_np') and not sx:
                sx = S(x, 'L3')
            if sx and sy:
                W(f"   {x} - {y}:")
                W('      ' + '  '.join(f"{int(f * st)}:{mae_at(sx['hist'], st, f) - mae_at(sy['hist'], st, f):+.3f}"
                                       for f in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)))
            else:
                W(f"   {x} - {y}:  (缺运行, 暂不能算)")

    W('\n最后 3 次验证的全局 MAE:')
    for lab, n, lad, sd, s in rows:
        if s:
            W(f"   {lab:<20}" + '  '.join(f"{h['step']}:{h['mae']:.3f}" for h in s['hist'][-3:]))
    if t_all is not None:
        W(f'\n本次总用时 {(time.time() - t_all) / 60:.1f} 分钟')
    with open(os.path.join(HERE, f'batch_{preset}_report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    # ---- 曲线
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        for lab, n, lad, sd, s in rows:
            if not s:
                continue
            ls = '-' if (n, lad, sd) in new_set else '--'
            stp = [h['step'] for h in s['hist']]
            ax[0].plot(stp, [h['mae'] for h in s['hist']], ls, label=lab + (' *' if ls == '-' else ''))
            ax[1].plot(stp, [h['mae_o2'] for h in s['hist']], ls, label=lab + (' *' if ls == '-' else ''))
        ax[0].set_title(f'{preset}: val MAE (all street pixels), dB   (solid * = new in this batch)')
        ax[1].set_title(f'{preset}: val MAE, o>=2, dB')
        for x in ax:
            x.set_xlabel('step'); x.grid(alpha=.3); x.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, f'batch_{preset}_curves.png'), dpi=110)
        plt.close(fig)
        print(f'曲线已写入 batch_{preset}_curves.png')
    except Exception as ex:
        print(f'(画图跳过: {ex})')
    return lines


# ---------------------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', required=True, choices=list(PRESETS))
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--code_dir', default=None)
    ap.add_argument('--skip_smoke', action='store_true')
    ap.add_argument('--report_only', action='store_true')
    ap.add_argument('--only', default='', help='只训练这些配置 (逗号分隔), 报告照常全出')
    a = ap.parse_args()
    try:
        import train_unified3 as T
    except ModuleNotFoundError as ex:
        if getattr(ex, 'name', '') == 'train_unified3':
            sys.exit('找不到 train_unified3.py: 请把它和本脚本放在同一个文件夹 ' + HERE)
        raise
    if a.code_dir is None:
        a.code_dir = T.CODE_DIR
    P = PRESETS[a.preset]
    only = [s for s in a.only.split(',') if s]
    todo = [(n, sd) for sd in P['train_seeds'] for n in P['train'] if (not only or n in only)]
    t_all = time.time()
    print('=' * 78)
    print('run_batch4', time.strftime('%Y-%m-%d %H:%M'), f" preset={a.preset}  ladder={P['ladder']}  "
          f"steps={P['steps']}  train_unified3 版本 {getattr(T, '__version__', '?')}")
    print('   ' + P['title'])
    print('=' * 78, flush=True)

    # ---- 0. 参数校验
    for n, sd in todo:
        try:
            parse(T, n, P['ladder'], P['steps'], sd, a)
        except SystemExit:
            print(f'\n!! 配置 {n} 通不过 train_unified3.py 的参数校验 (见上一行报错)。')
            sys.exit(1)

    if not a.report_only:
        import torch

        def cleanup():
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        pending = []
        for n, sd in todo:
            if load_summary(T, n, P['ladder'], P['steps'], sd, a):
                print(f'   已完成, 跳过: {n} seed={sd}')
            else:
                pending.append((n, sd))
        if not pending:
            print('   本预设要训练的运行都已完成.')

        # ---- 1. 冒烟 (每个待训练的配置 40 步; 同一配置多个种子只冒烟一次)
        smoke_ms = {}
        if pending and not a.skip_smoke:
            print('\n[1] 冒烟测试 (每个配置 40 步)', flush=True)
            for n in dict.fromkeys(n for n, _ in pending):
                try:
                    r = T.run(parse(T, n, P['ladder'], P['steps'], P['train_seeds'][0], a, smoke=True))
                    smoke_ms[n] = r['ms_per_step']
                except Exception:
                    print(f'\n!! 冒烟失败: {n}')
                    traceback.print_exc()
                    print('\n请把上面的报错 (最后 30 行) 发给我, 先不要继续。')
                    sys.exit(1)
                cleanup()
            print('\n冒烟通过.')

        # ---- 预计用时: 优先用已完成运行的实测速度
        if pending:
            meas = measured_ms_per_step(os.path.join(HERE, 'runs'))
            tot = 0.0
            print('预计用时 (含验证开销约 6%):')
            for n, sd in pending:
                mdl = CFG[n]['model']
                if mdl in meas:
                    ms, src = meas[mdl], '按已完成运行实测'
                elif n in smoke_ms:
                    ms, src = smoke_ms[n], '按冒烟估计, 通常偏高'
                else:
                    ms, src = float('nan'), '无法估计'
                m = ms * P['steps'] / 60000.0 * 1.06
                tot += 0 if m != m else m
                print(f'   {n:<14} seed={sd}  {ms:6.0f} ms/步  ->  约 {m:5.0f} 分钟  ({src})')
            print(f'   合计约 {tot / 60:.1f} 小时', flush=True)

        # ---- 2. 训练
        if pending:
            print('\n[2] 训练', flush=True)
        for n, sd in pending:
            try:
                T.run(parse(T, n, P['ladder'], P['steps'], sd, a))
            except Exception:
                print(f'\n!! 训练失败: {n} seed={sd}  (继续下一个)')
                traceback.print_exc()
            cleanup()

    print('\n[3] 汇总', flush=True)
    write_report(T, a.preset, P, a, t_all)


if __name__ == '__main__':
    main()
