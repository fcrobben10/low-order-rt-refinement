# -*- coding: utf-8 -*-
r"""
label_check.py —— 标签实验的两项补充检查                                     版本 v1 (2026-12-15)
=========================================================================================
放到:  D:\paper2\code_working\mycode20261126\label_check.py   (与 label_exp.py 同目录)
依赖 (都已存在): label_exp.py 及它用到的 train_unified3.py / eval_final2.py / run_batch4.py
       runs\L2_ours_x1f_d16_n36000_s0\best.pth          老师 (1/16 精修)
       runs\L3_ours_x1f_np_n36000_s0\best.pth           对照 (只用几何, 全量真四阶标签)
       label_exp\student_pseudo16\best.pth              学生 (只用几何, 混合标签)
只读上述检查点; 不改 label_exp\ 与 runs\ 下任何已有文件, 只新建下面列出的输出。

步骤:
  labels  精修标签本身的质量。label_exp 报告里的 1.155 dB 只抽了排序后最前面的 1000 对,
          也就是编号最小的十几张训练图, 不一定有代表性。这里改为全部 42000 个用精修标签的
          训练对, 外加验证子集和测试集, 对每一对算:
            IRT2HR (廉价档) 与 老师输出 (量化到 8 比特, 与训练时一致) 相对真 IRT4HR 的
            街道 MAE 和平均偏差 (带符号, 负值 = 比四阶暗)。
          报告: 各集合总体数、老师/廉价档之比、按地图编号分段、最差的几张图,
                并复算 1000 对抽样的那个数作核对 (应为 1.155)。
          GPU 约 5-10 分钟; 结果缓存到 label_exp\label_check_cache.npz, 再次运行直接读缓存。
  geo     只用几何 + 少量真四阶标签 (1/16、1/8 训练图, 不用精修标签) 的对照。
          若 runs\ 下已有训完的 L3_ours_x1f_np_d16 / _d8 检查点, 在测试集上与学生、对照一起评,
          含逐图配对检验; 没有就跳过。GPU 每个约 1 分钟。
          (这两个检查点用 train_unified3.py 现成的参数训练, 命令见对话。)
输出 (都在 label_exp\ 下, 文件名带时间或为新文件):
  label_check_report_<时间>.txt    报告
  label_check_permap.csv            逐图数 (集合, 地图, 对数, 两者 MAE 与偏差)
  label_check_cache.npz             labels 步骤的缓存
运行 (PowerShell):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe label_check.py --stages labels
    D:\paper2\.venv\Scripts\python.exe label_check.py --stages labels,geo
"""
import os, sys, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def P(*x):
    print(*x, flush=True)


# ============================================================================ 纯 numpy 部分 (分析)
def mae(A, C, DB):
    return float(A.sum() / max(C.sum(), 1) * DB)


def per_map_sums(maps, A, B, C):
    um = np.unique(maps)
    pos = np.searchsorted(um, maps)
    n = np.bincount(pos, minlength=len(um))
    sA = np.bincount(pos, weights=A, minlength=len(um))
    sB = np.bincount(pos, weights=B, minlength=len(um))
    sC = np.bincount(pos, weights=C, minlength=len(um))
    return um, n, sA, sB, sC


def analyze_labels(R, DB, n_sample=1000, n_blocks=10, n_worst=5):
    """R: 缓存字典。返回 (报告行, csv 行)"""
    L, rows = [], ['set,map,n_pairs,irt2hr_mae_db,teacher_mae_db,irt2hr_bias_db,teacher_bias_db']
    L.append('[labels] 精修标签 (老师输出, 量化到 8 比特) 与 IRT2HR 相对真 IRT4HR 的街道误差 (dB); '
             '偏差 = 平均带符号误差, 负值表示比四阶暗')
    L.append(f"   {'集合':<14}{'对数':>7}{'图数':>6}   {'IRT2HR MAE':>10}{'老师 MAE':>10}{'老师/IRT2HR':>12}"
             f"   {'IRT2HR 偏差':>11}{'老师偏差':>9}")
    names = [('train_pseudo', '用精修标签的训练对'), ('val', '验证子集'), ('test', '测试集')]
    for key, label in names:
        C = R[f'{key}_C']
        mi, mt = mae(R[f'{key}_ident_A'], C, DB), mae(R[f'{key}_teachq_A'], C, DB)
        bi, bt = mae(R[f'{key}_ident_B'], C, DB), mae(R[f'{key}_teachq_B'], C, DB)
        nm = len(np.unique(R[f'{key}_maps']))
        L.append(f"   {key:<14}{len(C):>7}{nm:>6}   {mi:>10.3f}{mt:>10.3f}{mt / max(mi, 1e-9):>12.3f}"
                 f"   {bi:>+11.3f}{bt:>+9.3f}   ({label})")
    if 'test_teach_A' in R:
        L.append(f"   测试集上老师不量化的 MAE {mae(R['test_teach_A'], R['test_C'], DB):.3f} dB "
                 f"(应与 label_exp 报告里 teacher 一行的 0.494 一致; 与上面量化后的数之差 = 8 比特量化的影响)")
    # 复算 label_exp 的 1000 对抽样
    k = min(n_sample, len(R['train_pseudo_C']))
    s = slice(0, k)
    ms = np.unique(R['train_pseudo_maps'][s])
    L.append(f"   核对: label_exp 抽的前 {k} 对 (地图 {ms.min()}–{ms.max()}, 共 {len(ms)} 张) "
             f"老师 {mae(R['train_pseudo_teachq_A'][s], R['train_pseudo_C'][s], DB):.3f} dB (报告为 1.155), "
             f"IRT2HR {mae(R['train_pseudo_ident_A'][s], R['train_pseudo_C'][s], DB):.3f} dB")
    # 按地图编号分段
    L.append('')
    L.append('   按地图编号分段 (训练图按编号等分成若干段; 验证、测试各自一段)')
    L.append(f"   {'段':<18}{'图数':>5}   {'IRT2HR MAE':>10}{'老师 MAE':>10}{'老师/IRT2HR':>12}{'老师偏差':>10}")
    per = {}
    for key, _ in names:
        per[key] = per_map_sums(R[f'{key}_maps'], R[f'{key}_ident_A'], R[f'{key}_teachq_A'], R[f'{key}_C'])
        per[key + '_B'] = per_map_sums(R[f'{key}_maps'], R[f'{key}_ident_B'], R[f'{key}_teachq_B'], R[f'{key}_C'])
    um, n, sAi, sAt, sC = per['train_pseudo']
    _, _, sBi, sBt, _ = per['train_pseudo_B']
    for grp in np.array_split(np.arange(len(um)), n_blocks):
        if len(grp) == 0:
            continue
        c = max(sC[grp].sum(), 1)
        mi, mt, bt = sAi[grp].sum() / c * DB, sAt[grp].sum() / c * DB, sBt[grp].sum() / c * DB
        L.append(f"   train {um[grp[0]]:>3}–{um[grp[-1]]:<3}{'':>6}{len(grp):>5}   {mi:>10.3f}{mt:>10.3f}"
                 f"{mt / max(mi, 1e-9):>12.3f}{bt:>+10.3f}")
    for key in ('val', 'test'):
        u, _, a_i, a_t, c_ = per[key]
        _, _, _, b_t, _ = per[key + '_B']
        c = max(c_.sum(), 1)
        mi, mt = a_i.sum() / c * DB, a_t.sum() / c * DB
        L.append(f"   {key:<5} {u.min():>3}–{u.max():<3}{'':>6}{len(u):>5}   {mi:>10.3f}{mt:>10.3f}"
                 f"{mt / max(mi, 1e-9):>12.3f}{b_t.sum() / c * DB:>+10.3f}")
    # 逐图分布与最差的图
    L.append('')
    mt_map = sAt / np.maximum(sC, 1) * DB
    mi_map = sAi / np.maximum(sC, 1) * DB
    q = np.percentile(mt_map, [10, 50, 90])
    L.append(f"   用精修标签的 {len(um)} 张训练图, 逐图老师 MAE 的 10/50/90 分位: {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f} dB; "
             f"老师优于 IRT2HR 的图 {int((mt_map < mi_map).sum())}/{len(um)}")
    L.append(f"   逐图老师 MAE 与 IRT2HR MAE 的相关系数 {np.corrcoef(mi_map, mt_map)[0, 1]:.3f}")
    L.append(f'   老师误差最大的 {n_worst} 张训练图:  地图 (对数)  IRT2HR -> 老师')
    for i in np.argsort(-mt_map)[:n_worst]:
        L.append(f"      {um[i]:>4} ({n[i]:>2})  {mi_map[i]:.3f} -> {mt_map[i]:.3f}")
    for key, _ in names:
        u, nn, a_i, a_t, c_ = per[key]
        _, _, b_i, b_t, _ = per[key + '_B']
        cc = np.maximum(c_, 1)
        for j in range(len(u)):
            rows.append(f"{key},{u[j]},{nn[j]},{a_i[j] / cc[j] * DB:.4f},{a_t[j] / cc[j] * DB:.4f},"
                        f"{b_i[j] / cc[j] * DB:.4f},{b_t[j] / cc[j] * DB:.4f}")
    return L, rows


# ============================================================================ 需要 torch 的部分
def load_libs():
    import label_exp as L
    from run_batch4 import make_argv
    return L, make_argv


def pair_sums(torch, runner, data, idx, dev, quant, bs, tag):
    """逐对: 街道 |误差| 之和 A, 带符号误差之和 B, 街道像素数 C (归一化单位)"""
    n = len(idx)
    A, B, C = np.zeros(n), np.zeros(n), np.zeros(n)
    t0, nxt = time.time(), 5000
    for s in range(0, n, bs):
        e = min(s + bs, n)
        b = data.batch(idx[s:e], dev)
        with torch.no_grad():
            p = runner.predict(b).clamp(0, 1)
            if quant:
                p = torch.round(p * 255.0) / 255.0
            st = b['street'].double()
            d = (p.double() - b['hi'].double()) * st
            A[s:e] = d.abs().flatten(1).sum(1).cpu().numpy()
            B[s:e] = d.flatten(1).sum(1).cpu().numpy()
            C[s:e] = st.flatten(1).sum(1).cpu().numpy()
        if e >= nxt or e == n:
            el = time.time() - t0
            P(f'     {tag}: {e}/{n} 对, {el / 60:.1f} 分, 预计还需 {el / e * (n - e) / 60:.1f} 分')
            nxt += 5000
    return A, B, C


def stage_labels(L, out, dev, bs):
    T, torch = L.T, L.torch
    cache = os.path.join(out, 'label_check_cache.npz')
    if os.path.exists(cache):
        P(f'[labels] 读缓存 {cache}')
        R = dict(np.load(cache))
    else:
        data = T.Packed(L.PACKED, 'L2')
        lab_idx, n_keep, n_all = T.subset_train(data, 16)
        rest = np.setdiff1d(data.train_idx, lab_idx)
        sets = [('train_pseudo', rest), ('val', np.asarray(data.val_idx)), ('test', np.asarray(data.test_idx))]
        teacher = L.load_net('ours_x1f_d16', 'L2', dev)
        ident = T.SimpleRunner('identity')
        P(f'[labels] 有四阶标签的训练图 {n_keep}/{n_all} 张; 用精修标签的训练对 {len(rest)} 个')
        R = {}
        for key, idx in sets:
            R[f'{key}_idx'] = idx
            R[f'{key}_maps'] = np.asarray(data.pairs[idx, 0])
            runs = [('ident', ident, False), ('teachq', teacher, True)]
            if key == 'test':
                runs.append(('teach', teacher, False))
            for rn, r, q in runs:
                A, B, C = pair_sums(torch, r, data, idx, dev, q, bs, f'{key}/{rn}')
                R[f'{key}_{rn}_A'], R[f'{key}_{rn}_B'], R[f'{key}_C'] = A, B, C
        np.savez_compressed(cache, **R)
        P(f'[labels] 已缓存到 {cache}')
    lines, rows = analyze_labels(R, T.DB)
    with open(os.path.join(out, 'label_check_permap.csv'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rows) + '\n')
    return lines


def np_args(L, make_argv, div):
    cfg = dict(model='ours', mode='x1f', res=False, prior='off', data_div=div)
    return L.T.parse_args(make_argv(cfg, 'L3', L.STEPS, L.SEED, L.PACKED, L.T.CODE_DIR))


def stage_geo(L, make_argv, out, dev, divs):
    T = L.T
    found, lines = [], ['[geo] 只用几何的网络: 全量真四阶 (对照) / 混合标签 (学生) / 少量真四阶 (不用精修标签)']
    for div in divs:
        a = np_args(L, make_argv, div)
        rdir = os.path.join(a.runs_dir, T.run_name(a))
        if os.path.exists(os.path.join(rdir, 'summary.json')) and os.path.exists(os.path.join(rdir, 'best.pth')):
            found.append((div, a, rdir))
        else:
            lines.append(f'   没有训完的 {T.run_name(a)} (缺 summary.json 或 best.pth), 跳过 1/{div}')
    sdir = os.path.join(out, 'student_pseudo16')
    if not found:
        lines.append('   没有可评的少量真四阶检查点, 本步骤跳过')
        return lines
    if not os.path.exists(os.path.join(sdir, 'best.pth')):
        raise Exception(f'没有学生检查点 {sdir}\\best.pth')
    dev_ = dev
    data = T.Packed(L.PACKED, 'L2')
    idx, occ = data.test_idx, data.occ_test
    maps = np.asarray(data.pairs[idx, 0])
    sa = L.run_args('ours_x1f_np', 'L3', L.STEPS)
    student = T.Runner(sa.model, sa.mode, sa.res, dev_, sa.geo, sa.prior)
    student.net.load_state_dict(T.tload(os.path.join(sdir, 'best.pth'), dev_))
    student.eval()
    lab16, k16, nall = T.subset_train(data, 16)
    entries = [('control: IRT4 labels, all maps', L.load_net('ours_x1f_np', 'L3', dev_)),
               (f'student: hybrid labels ({k16} IRT4 + refined)', student)]
    for div, a, rdir in found:
        r = T.Runner(a.model, a.mode, a.res, dev_, a.geo, a.prior)
        r.net.load_state_dict(T.tload(os.path.join(rdir, 'best.pth'), dev_))
        r.eval()
        _, kk, _ = T.subset_train(data, div)
        entries.append((f'IRT4 labels, 1/{div} maps only ({kk})', r))
    lines.append(f'   测试集 {len(idx)} 对, 目标一律为真 IRT4HR; 训练图共 {nall} 张')
    Ms = {}
    for name, r in entries:
        t0 = time.time()
        Ms[name] = L.test_metrics(r, data, idx, occ, dev_)
        lines.append(L.describe(name, Ms[name]))
        P(lines[-1], f'  ({time.time() - t0:.0f} s)')
    ctl, stu = entries[0][0], entries[1][0]
    for name, _ in entries[2:]:
        lines.append(L.paired(Ms[name], Ms[stu], maps, f'{name} - 学生'))
        lines.append(L.paired(Ms[name], Ms[ctl], maps, f'{name} - 对照'))
    for div, a, rdir in found:
        import json
        sm = json.load(open(os.path.join(rdir, 'summary.json'), encoding='utf-8'))
        lines.append(f"   1/{div}: 训练 {sm.get('train_min', float('nan')):.1f} 分, 最优步 {sm.get('best_step')}, "
                     f"训练对 {sm.get('n_train_pairs')}")
    return lines


# ============================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='labels,geo')
    ap.add_argument('--bs', type=int, default=16, help='labels 步骤的 batch (显存不够就改小)')
    ap.add_argument('--divs', default='16,8', help='geo 步骤找哪些 1/k 的检查点')
    a = ap.parse_args()
    L, make_argv = load_libs()
    L.T.add_code_dir(L.T.CODE_DIR)
    dev = 'cuda' if L.torch.cuda.is_available() else 'cpu'
    out = os.path.join(HERE, 'label_exp')
    os.makedirs(out, exist_ok=True)
    stages = [s.strip() for s in a.stages.split(',') if s.strip()]
    lines = ['=' * 100, f'label_check  {time.strftime("%Y-%m-%d %H:%M")}  device={dev}  步骤 {stages}', '=' * 100]
    for s in stages:
        if s == 'labels':
            part = stage_labels(L, out, dev, a.bs)
        elif s == 'geo':
            part = stage_geo(L, make_argv, out, dev, [int(x) for x in a.divs.split(',') if x.strip()])
        else:
            raise Exception(f'未知步骤 {s}')
        lines += part + ['']
        P('\n'.join(part))
    rep = os.path.join(out, f'label_check_report_{time.strftime("%Y%m%d_%H%M%S")}.txt')
    with open(rep, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    P(f'\n完成。报告: {rep}')


if __name__ == '__main__':
    main()
