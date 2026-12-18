# -*- coding: utf-8 -*-
r"""
sec2_train.py —— 在训练图上重算 §2.3 的差距统计, 与测试集同口径对照, 并按训练图重画图 2      版本 v1 (2026-12-15)
=========================================================================================
放到:  D:\paper2\code_working\mycode20261126\sec2_train.py
依赖 (都已存在): sec2_stats.py  pack_data.py  make_assets.py  make_figs3.py;  数据 E:\data\packed
只用 CPU, 只读数据, 不碰 GPU。输出到 paper_assets\sec2_train_<时间>\ (每次新建, 不覆盖任何已有文件)
运行:
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe sec2_train.py --smoke     试跑, 训练、测试各 40 对, 约 1 分钟
    D:\paper2\.venv\Scripts\python.exe sec2_train.py             正式, 约 12-15 分钟
做什么:
  训练图  561 张训练图, 每张取 0、10、……、70 号发射机 (与验证子集同一取法), 共 4488 对;
          遮挡深度现场计算, 与 pack_data 生成 occ_test 用同一个函数、同一种取整
  测试集  5600 对, 用已存的 occ_test; 与训练图走同一段统计代码 (sec2_stats.Acc), 两边可以逐项对照
输出:
  sec2_train_report.txt   ① "论文里用到的数" 对照表: 每一项标明出现在哪一段, 测试集 -> 训练图
                          ② 两份完整统计 (格式同 sec2_stats_report.txt)
  sec2_train.json         训练图统计, 格式同 paper_assets\sec2.json
  Fig2_gap.pdf / .png     按训练图重画的图 2, 样式同 make_figs3
"""
import os, sys, time, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import sec2_stats as S2
from pack_data import occlusion_count_map
import make_figs3 as MF

NAMES = {'L2': 'order ladder (IRT2HR -> IRT4HR)', 'L3': 'legacy ladder (legacy IRT2 -> IRT4HR)'}


def P(*x):
    print(*x, flush=True)


def load(packed):
    def L(f, mm=False):
        p = os.path.join(packed, f + '.npy')
        if not os.path.exists(p):
            raise Exception(f'缺文件: {p}')
        return np.load(p, mmap_mode='r' if mm else None)
    return {'pairs': L('pairs'), 'split': L('split'), 'tx': L('tx'), 'bld': L('bld'),
            'test_idx': L('test_idx'), 'occ_test': L('occ_test', True),
            'gains': {k: L('gain_' + k, True) for k in ('old2', 'hr2', 'hr4')}}


def train_pairs(D, tx_step):
    """训练图上, 每张图取发射机编号能被 tx_step 整除的那些对"""
    sel = (D['split'] == 0) & (D['pairs'][:, 1] % tx_step == 0)
    return np.flatnonzero(sel)


# ============================================================================ 统计
def accumulate(D, idx, occ_source, tag):
    """occ_source = 'compute' 现场算遮挡深度; 否则为与 idx 对齐的遮挡深度数组 (测试集的 occ_test)"""
    rng = np.random.default_rng(0)
    acc = {k: S2.Acc() for k in S2.LADDERS}
    t0, n = time.time(), len(idx)
    for j in range(n):
        k = int(idx[j])
        bm = D['bld'][D['pairs'][k, 0]]
        street = bm == 0
        ty, tx = float(D['tx'][k, 0]), float(D['tx'][k, 1])
        if isinstance(occ_source, str):
            occ = occlusion_count_map(bm > 0, int(ty), int(tx))
        else:
            occ = np.asarray(occ_source[j])
        hi = np.asarray(D['gains']['hr4'][k])
        for name, (lo_k, _, _) in S2.LADDERS.items():
            acc[name].add(np.asarray(D['gains'][lo_k][k]), hi, street, occ, ty, tx, rng, 500)
        if (j + 1) % 500 == 0 or j + 1 == n:
            el = time.time() - t0
            P(f'   {tag}: {j + 1}/{n} 对, 已用 {el / 60:.1f} 分, 预计还需 {el / (j + 1) * (n - j - 1) / 60:.1f} 分')
    return acc


def summarize(acc):
    """格式同 make_assets.stage_sec2 写出的 sec2.json, 另加负 Δ 位置表"""
    out = {}
    for name in S2.LADDERS:
        A = acc[name]
        area = A.hist.sum(1)
        sa, so, sg = np.concatenate(A.sa), np.concatenate(A.so), np.concatenate(A.sg)
        out[name] = {'n_pairs': int(A.n_img),
                     'strata': [S2.hist_stats(A.hist[o]) for o in range(3)], 'all': S2.hist_stats(A.hist.sum(0)),
                     'area_%': (100 * area / max(area.sum(), 1)).tolist(),
                     'cls0': A.cls0.tolist(), 'clsF': A.clsF.tolist(),
                     'spearman_occ': S2.spearman(sa, so), 'spearman_grad': S2.spearman(sa, sg),
                     'neg': A.neg.tolist()}
    return out


# ============================================================================ 论文里用到的数
def pct(a, b):
    return 100.0 * a / max(b, 1)


def key_numbers(s):
    """返回 [(出现位置, 说明, {L3: 值, L2: 值} 或单值)], 都按论文原来的口径"""
    rows = []
    a2 = s['L2']['area_%']
    rows.append(('§2.3 P1', '三层面积占比 % (o=0 / o=1 / o>=2)', f'{a2[0]:.1f} / {a2[1]:.1f} / {a2[2]:.1f}'))
    for lad in ('L3', 'L2'):
        d = s[lad]
        cls = np.array(d['cls0'], float)
        dmax = max(pct(cls[o, 3], cls[o].sum()) for o in range(3))
        rows.append(('§2.3 P3', f'{lad} 仅廉价档有路径 (D 类), 三层中最大占比 %', f'{dmax:.2f}'))
    st3, st2 = s['L3']['strata'], s['L2']['strata']
    rows.append(('§2.3 P3', '旧档 o=1 / o>=2: 增益 >1 dB 的像素 %', f"{st3[1]['gt1']:.1f} / {st3[2]['gt1']:.1f}"))
    rows.append(('§2.3 P3', '旧档 o=1 / o>=2: 损失 >1.25 dB 的像素 %', f"{st3[1]['neg125']:.1f} / {st3[2]['neg125']:.1f}"))
    rows.append(('§2.3 P3', '阶数 o>=2: 增益 >1 dB % 对 损失 >1.25 dB %', f"{st2[2]['gt1']:.1f} 对 {st2[2]['neg125']:.1f}"))
    rows.append(('§2.3 P3', '阶数 o=1: 增益 >1 dB % 对 损失 >1.25 dB %', f"{st2[1]['gt1']:.1f} 对 {st2[1]['neg125']:.1f}"))
    for lad in ('L2', 'L3'):
        g = np.array(s[lad]['neg'], float)       # [距离段 0-50/50-100/100-150/150+, 远离/贴近建筑, (像素数, 损失>1.25, 损失>0)]
        near50 = pct(g[0, 1, 1], g[0, 1, 0])
        far150n, far150f = pct(g[3, 1, 1], g[3, 1, 0]), pct(g[3, 0, 1], g[3, 0, 0])
        rows.append(('§2.3 P3', f'{lad} 损失 >1.25 dB %: 离发射机 50 px 内且贴近建筑 / 150 px 外贴近建筑 / 150 px 外远离建筑',
                     f'{near50:.1f} / {far150n:.1f} / {far150f:.1f}'))
    for lad in ('L3', 'L2'):
        st = s[lad]['strata']
        e = [x['e2'] for x in st]
        et = max(sum(e), 1e-9)
        area = s[lad]['area_%']
        rows.append(('§2.3 P4、摘要、贡献、结论、§3.4', f'{lad} 遮挡街道 (o>=1): 面积 % / 差距能量 %',
                     f'{area[1] + area[2]:.1f} / {100 * (e[1] + e[2]) / et:.1f}'))
        rows.append(('§2.3 P4、§3.4', f'{lad} 多层遮挡 (o>=2): 面积 % / 差距能量 %', f'{area[2]:.1f} / {100 * e[2] / et:.1f}'))
        rows.append(('§2.3 P4', f'{lad} 视距街道平均 |Δ| (dB)', f"{st[0]['mabs']:.2f}"))
        rows.append(('§2.3 P4', f'{lad} 各层平均 |Δ| (dB, o=0 / 1 / >=2)',
                     f"{st[0]['mabs']:.2f} / {st[1]['mabs']:.2f} / {st[2]['mabs']:.2f}"))
        rows.append(('§2.3 P4', f'{lad} Spearman(|Δ|, 遮挡深度) / Spearman(|Δ|, 梯度)',
                     f"{s[lad]['spearman_occ']:.2f} / {s[lad]['spearman_grad']:.2f}"))
    for lad in ('L3', 'L2'):
        c0, cF = np.array(s[lad]['cls0'], float), np.array(s[lad]['clsF'], float)
        rows.append(('§2.3 P5', f'{lad} 仅 IRT4HR 有路径 (B 类) 占全部街道 %: 有无路径口径 / -127 dB 口径',
                     f'{pct(c0[:, 1].sum(), c0.sum()):.2f} / {pct(cF[:, 1].sum(), cF.sum()):.2f}'))
        rows.append(('§2.3 P5', f'{lad} o>=2 中 B 类 % (有无路径口径)', f'{pct(c0[2, 1], c0[2].sum()):.1f}'))
    rows.append(('§3.4', '阶数 o>=2 的 |Δ| 第 90 百分位 (dB)', f"{st2[2]['a90']:.2f}"))
    rows.append(('§3.4', '旧档 o>=2 的 |Δ| 中位数 (dB)', f"{st3[2]['a50']:.2f}"))
    return rows


def full_report(s, title):
    lines = [f'\n######## {title}']
    for name in ('L3', 'L2'):
        d = s[name]
        area = np.array(d['area_%'])
        e_tot = max(sum(x['e2'] for x in d['strata']), 1e-9)
        lines.append(f"\n=== {name}: {NAMES[name]}  ({d['n_pairs']} 对) ===")
        lines.append(f"{'层':<8}{'面积%':>7}{'均Δ':>7}{'均|Δ|':>7}{'RMSE':>7}{'|Δ|P50':>8}{'P90':>7}{'P99':>7}"
                     f"{'Δ=0%':>7}{'Δ<0%':>7}{'Δ<-1.25%':>10}{'Δ>1%':>7}{'能量%':>7}")
        for o in range(3):
            x = d['strata'][o]
            lines.append(f"{S2.STRATA[o]:<8}{area[o]:>7.1f}{x['mean']:>7.2f}{x['mabs']:>7.2f}{x['rmse']:>7.2f}"
                         f"{x['a50']:>8.2f}{x['a90']:>7.2f}{x['a99']:>7.2f}{x['zero']:>7.1f}{x['neg']:>7.2f}"
                         f"{x['neg125']:>10.2f}{x['gt1']:>7.1f}{100 * x['e2'] / e_tot:>7.1f}")
        for lab, key in (('阈值=0 (有无路径)', 'cls0'), ('阈值=-127 dB', 'clsF')):
            cls = np.array(d[key], float)
            lines.append(f'  四类像素, {lab} (行内 %; A 都无  B 仅 IRT4HR 有  C 都有  D 仅廉价档有)')
            for o in range(3):
                r = cls[o]
                lines.append(f'     {S2.STRATA[o]:<6}' + ''.join(f'{c}:{pct(v, r.sum()):6.2f}  ' for c, v in zip('ABCD', r)))
        lines.append(f"  Spearman(|Δ|, o) = {d['spearman_occ']:.3f}   Spearman(|Δ|, 梯度) = {d['spearman_grad']:.3f}")
        g = np.array(d['neg'], float)
        lines.append('  损失 >1.25 dB % / 损失 >0 %  (行: 离发射机 px; 列: 远离建筑 / 贴近建筑 <=2 px)')
        for k in range(4):
            lab = f"{S2.Acc.DB[k]}-{S2.Acc.DB[k + 1] if S2.Acc.DB[k + 1] < 1e8 else 'inf'}"
            row = f'     {lab:<9}'
            for e in (0, 1):
                row += f'{pct(g[k, e, 1], g[k, e, 0]):8.2f} / {pct(g[k, e, 2], g[k, e, 0]):<6.2f}'
            lines.append(row)
    return lines


# ============================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--tx_step', type=int, default=10, help='每张训练图取编号能被它整除的发射机; 1 = 全部 80 个 (约慢 10 倍)')
    ap.add_argument('--smoke', action='store_true', help='试跑: 训练、测试各 40 对')
    a = ap.parse_args()
    t0 = time.time()
    D = load(a.packed)
    tr = train_pairs(D, a.tx_step)
    te = np.asarray(D['test_idx'])
    occ_te = D['occ_test']
    if a.smoke:
        tr, te, occ_te = tr[:40], te[:40], occ_te[:40]
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = os.path.join(MF.MA.OUT, ('sec2_train_smoke_' if a.smoke else 'sec2_train_') + stamp)
    os.makedirs(out)
    n_maps = len(np.unique(D['pairs'][tr, 0]))
    P(f'输出文件夹 {out}')
    P(f'训练图 {n_maps} 张, {len(tr)} 对 (发射机步长 {a.tx_step}); 测试集 {len(te)} 对')

    s_tr = summarize(accumulate(D, tr, 'compute', '训练图'))
    s_te = summarize(accumulate(D, te, occ_te, '测试集'))

    lines = ['=' * 100, f'sec2_train  {time.strftime("%Y-%m-%d %H:%M")}  训练图 {n_maps} 张 {len(tr)} 对; 测试集 {len(te)} 对',
             '=' * 100, '', '[论文里用到的数]  测试集 (原口径) -> 训练图 (新口径); 位置指 V1.3.3 原文']
    k_te, k_tr = key_numbers(s_te), key_numbers(s_tr)
    for (where, what, v_te), (_, _, v_tr) in zip(k_te, k_tr):
        lines.append(f'   {where:<26} {what}')
        lines.append(f'   {"":<26}   测试集 {v_te:<22} 训练图 {v_tr}')
    lines += full_report(s_tr, f'训练图 ({len(tr)} 对)')
    lines += full_report(s_te, f'测试集 ({len(te)} 对)')

    with open(os.path.join(out, 'sec2_train.json'), 'w', encoding='utf-8') as f:
        json.dump(s_tr, f, ensure_ascii=False)
    plt = MF.MA.style()
    MF.OUT3 = out
    MF.fig2(plt, s_tr)
    lines.append(f'\n图 2 已按训练图重画: {out}\\Fig2_gap.pdf / .png;  总用时 {(time.time() - t0) / 60:.1f} 分')
    with open(os.path.join(out, 'sec2_train_report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    P('\n'.join(lines[:60]))
    P(f'\n完成。报告: {out}\\sec2_train_report.txt')


if __name__ == '__main__':
    main()
