# -*- coding: utf-8 -*-
r"""
make_figs4.py —— 按对话 7.91 定下的规则重出图 3、图 4 和补充材料图 S2              版本 v1 (2026-12-16)
=========================================================================================================
放到:  D:\paper2\code_working\mycode20261126\make_figs4.py
依赖 (都已在这个文件夹里, 只读不写):
    make_assets.py  eval_final2.py  train_unified3.py  run_batch4.py
    final_eval\*.npz   final_eval2_summary.json
    runs\L2_ours_x1f_n36000_s0\best.pth   runs\L3_ours_x1f_n36000_s0\best.pth
    paper_assets\cdf.npz  qual_selection.json  empirical.json      E:\data\packed (只读)
运行 (约 1 分钟; 只对选出的 3 个测试对各推理一次, 有 GPU 用 GPU, 没有就用 CPU):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe make_figs4.py
可选参数:
    --pairs 123,456,789   不自动选行, 直接指定三行的测试对编号 (以后想换场景时用)
    --device cpu          强制用 CPU

选行规则 (只读 final_eval 里已有的逐对结果; 测试集早已评完, 这里不选模型、不调参):
    第一行  5600 个测试对中, IRT2HR 与精修 (种子 0) 的 MAE 之差最大的一对
    第二行  沿用现图第二行: IRT2HR 逐对 MAE 最接近中位数的一对 (与 paper_assets\qual_selection.json 核对)
    第三行  精修后逐图 MAE 上升的测试图 (三个种子取平均, 与表 S3 同一口径) 中,
            精修 (种子 0) 与 IRT2HR 的 MAE 之差最大的一对
    图中显示的都是种子 0 的精修结果, 与现图相同。

输出 (新建文件夹, 不覆盖任何已有文件): paper_assets\v4_<日期_时间>\
    Fig3_tails       通栏 2 x 2: 左列阶数阶梯, 右列旧档阶梯; 上行全部街道, 下行多层遮挡街道;
                     三条曲线: 低阶档 / 只用几何的本文网络 / 精修 (删去以 WNet 为骨干网络的精修)
    Fig4_qual        通栏 3 行 x 6 列, 阶数阶梯
    S2_qual_legacy   通栏 3 行 x 6 列, 旧档阶梯, 场景同图 4
    每张图出 .pdf (矢量, 字体嵌入) 和 .png (600 dpi); 两张定性图另出 .tif (600 dpi, LZW)
    figs4_report.txt       选行依据与候选、图上所有数字、正文 4.2-4.4 节用到的数的复核
    qual4_selection.json   三行的选取记录;  qual4_data.npz  图上用的数组
"""
import os, sys, time, json, argparse, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import make_assets as MA

DB, FLOOR, MM, OK = MA.DB, MA.FLOOR, MA.MM, MA.OKABE
R_COL = OK['verm']
# 图上的英文叫法集中在这里, 英文稿定名后只改这一处
TERMS = {'low': 'low tier', 'geo': 'geometry-only predictor (ours)'}
LAD = {'L2': dict(name='order ladder', lo='IRT2HR', ref='IRT2HR + refinement'),
       'L3': dict(name='legacy ladder', lo='legacy IRT2', ref='legacy IRT2 + refinement')}
RULES = ['largest MAE drop', 'median IRT2HR MAE', 'largest MAE rise']
RULES_ZH = ['精修使 MAE 降低最多', 'IRT2HR 的 MAE 位于中位数', '误差上升的图中上升最多']
OUT4 = os.path.join(MA.OUT, 'v4_' + time.strftime('%Y%m%d_%H%M%S'))
REP = []
FAILED = []


def W(s=''):
    print(s, flush=True)
    REP.append(s)


def need(p):
    if not os.path.exists(p):
        raise SystemExit(f'缺文件: {p}')
    return p


def pair_mae(M, k=3):
    return M['S'][:, k] / np.maximum(M['C'][:, k], 1) * DB


def f4(v):
    return ' / '.join(f'{x:.3f}' for x in v)


# ============================================================================ 逐对结果 (只读)
class Results:
    """final_eval\\<条目>.npz -> {(阶梯, 配置): {种子: 逐对指标}}"""

    def __init__(self, T, CFG, a):
        import eval_final2 as E2
        self.E2 = E2
        ents = E2.entries(T, CFG, a.packed, a.code_dir, os.path.join(HERE, 'runs'))
        self.res = {}
        for key, e in ents.items():
            p = os.path.join(HERE, 'final_eval', key + '.npz')
            if os.path.exists(p):
                z = np.load(p)
                self.res.setdefault((e['ladder'], e['cfg']), {})[e['seed']] = {k: z[k] for k in z.files}

    def get(self, lad, cfg, seed=None):
        d = self.res.get((lad, cfg))
        if not d:
            return None
        return [d[s] for s in sorted(d)] if seed is None else d.get(seed)

    def mapvals(self, lad, cfg, k=3):
        """逐图 MAE (dB); 多种子先逐图算再对种子取平均, 与 eval_final2 的检验口径相同"""
        ms = self.get(lad, cfg)
        if not ms:
            return None, None
        vs = [self.E2.per_map(M, M['maps'], k)[1] for M in ms]
        return self.E2.per_map(ms[0], ms[0]['maps'], k)[0], np.mean(vs, 0)

    def test(self, lad1, c1, lad2, c2, k=3):
        u1, v1 = self.mapvals(lad1, c1, k)
        u2, v2 = self.mapvals(lad2, c2, k)
        if v1 is None or v2 is None or not np.array_equal(u1, u2):
            return None
        d = v1 - v2
        lo, hi = self.E2.boot_ci(d)
        return dict(mean=float(d.mean()), lo=lo, hi=hi, p=self.E2.wilcoxon_p(d), better=int((d < 0).sum()), n=len(d))


# ============================================================================ 选行
def select_rows(R, a):
    Mi, M0 = R.get('L2', 'identity', 0), R.get('L2', 'ours_x1f', 0)
    if Mi is None or M0 is None:
        raise SystemExit('final_eval 里找不到 identity@L2 或阶数阶梯精修 (种子 0) 的逐对结果')
    if not np.array_equal(Mi['idx'], M0['idx']):
        raise SystemExit('identity 与精修的测试对顺序不一致, 停止')
    idx, maps = Mi['idx'].astype(np.int64), Mi['maps'].astype(np.int64)
    mi, m0 = pair_mae(Mi), pair_mae(M0)
    allr = R.get('L2', 'ours_x1f')
    mbar = np.mean([pair_mae(M) for M in allr], 0)
    sh2 = Mi['C'][:, 2] / np.maximum(Mi['C'][:, 3], 1)

    def line(j, note=''):
        return (f'   对 {int(idx[j]):6d} (图 {int(maps[j]):3d}, 多层遮挡占街道 {100 * sh2[j]:5.1f}%): '
                f'IRT2HR {mi[j]:.3f}  精修种子0 {m0[j]:.3f}  三种子均值 {mbar[j]:.3f}  差 {m0[j] - mi[j]:+.3f} dB {note}')

    W(f'\n[选行] 测试集 {len(idx)} 对, {len(np.unique(maps))} 张图; 阶数阶梯精修共 {len(allr)} 个种子, 图中显示种子 0')
    if a.pairs:
        want = [int(s) for s in a.pairs.split(',')]
        js = []
        for p in want:
            hit = np.flatnonzero(idx == p)
            if hit.size == 0:
                raise SystemExit(f'--pairs 里的 {p} 不是测试对')
            js.append(int(hit[0]))
        W('   (用 --pairs 手动指定, 不按规则选)')
        rules = [f'scene {i + 1}' for i in range(len(js))]
        for j in js:
            W(line(j))
    else:
        drop = mi - m0
        j1 = int(np.argmax(drop))
        W('第一行 (精修使 MAE 降低最多; 种子 0), 前 5 个候选:')
        for r, j in enumerate(np.argsort(-drop)[:5]):
            W(line(int(j), '<- 选中' if r == 0 else ''))
        j1b = int(np.argmax(mi - mbar))
        W(f'   按三种子均值选会是对 {int(idx[j1b])} ({"同一对" if j1b == j1 else "不同"})')

        j2 = int(np.argmin(np.abs(mi - np.quantile(mi, 0.5))))
        W('第二行 (IRT2HR 的 MAE 最接近中位数):')
        W(line(j2))
        try:
            old = json.load(open(os.path.join(MA.OUT, 'qual_selection.json'), encoding='utf-8'))
            p_old = int(old[1]['pair'])
            W(f"   现图第二行是对 {p_old}: {'一致' if p_old == int(idx[j2]) else '不一致!! 请把报告发我'}")
        except Exception as ex:
            W(f'   (没能读 qual_selection.json 核对: {ex})')

        um, vi = R.mapvals('L2', 'identity')
        _, vr = R.mapvals('L2', 'ours_x1f')
        v0 = R.E2.per_map(M0, maps)[1]
        rise, rise0 = um[vr > vi], um[v0 > vi]
        W(f'第三行: 精修后逐图 MAE 上升的图 (三种子均值) {rise.tolist()}; 只看种子 0 则为 {rise0.tolist()}')
        for m in rise:
            s = maps == m
            share = Mi['C'][s, 2].sum() / max(Mi['C'][s, 3].sum(), 1)
            k = int(np.flatnonzero(um == m)[0])
            W(f'   图 {int(m)}: IRT2HR {vi[k]:.3f} -> 精修 {vr[k]:.3f} dB (升 {vr[k] - vi[k]:+.3f}; 种子0 {v0[k]:.3f}), '
              f'多层遮挡占街道 {100 * share:.1f}%')
        cand = np.flatnonzero(np.isin(maps, rise))
        if cand.size == 0:
            W('   !! 没有误差上升的图, 改为在全部测试对里取上升最多的一对')
            cand = np.arange(len(idx))
        rise_pair = m0[cand] - mi[cand]
        j3 = int(cand[int(np.argmax(rise_pair))])
        W('   这些图里精修 (种子 0) 误差上升最多的前 5 对:')
        for r, j in enumerate(cand[np.argsort(-rise_pair)[:5]]):
            W(line(int(j), '<- 选中' if r == 0 else ''))
        js, rules = [j1, j2, j3], [f'scene {i + 1}\n({RULES[i]})' for i in range(3)]
    rows = [dict(row=i + 1, rule=rules[i].replace('\n', ' '), pair=int(idx[j]), map=int(maps[j]),
                 irt2hr_mae=float(mi[j]), refined_seed0_mae=float(m0[j]), refined_3seed_mae=float(mbar[j]),
                 o2_share=float(sh2[j]))
            for i, j in enumerate(js)]
    with open(os.path.join(OUT4, 'qual4_selection.json'), 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    return rows, rules


# ============================================================================ 推理 (3 对 x 2 条阶梯)
def run_rows(T, CFG, a, rows):
    import torch
    dev = a.device if a.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    W(f'\n[推理] 设备 {dev}; 精修网络取种子 0')
    arrs = {}
    for lad in ('L2', 'L3'):
        data = T.Packed(a.packed, lad)
        r = MA.make_runner(T, CFG, 'ours_x1f', lad, 0, a, dev)
        for i, row in enumerate(rows):
            b = data.batch(np.array([row['pair']]), dev)
            with torch.no_grad():
                pred = r.predict(b).clamp(0, 1)[0, 0].float().cpu().numpy()
            arrs[f'{lad}_{i}_lo'] = b['lo'][0, 0].cpu().numpy()
            arrs[f'{lad}_{i}_ref'] = pred
            arrs[f'{lad}_{i}_hi'] = b['hi'][0, 0].cpu().numpy()
            arrs[f'{lad}_{i}_bld'] = b['g'][0, 0].cpu().numpy()
            arrs[f'{lad}_{i}_tx'] = np.asarray(data.tx[row['pair']], dtype=np.float32)
        del r
        MA.free(dev)
    np.savez_compressed(os.path.join(OUT4, 'qual4_data.npz'), **arrs)
    return arrs


def check_rows(R, rows, arrs):
    """现算的 MAE 与 final_eval 里存的逐对 MAE 对一遍 (应在 0.01 dB 以内)"""
    W('\n[核对] 现算 MAE 与 final_eval 逐对结果 (输入 / 精修种子 0, dB)')
    for lad in ('L2', 'L3'):
        Mi, M0 = R.get(lad, 'identity', 0), R.get(lad, 'ours_x1f', 0)
        for i, row in enumerate(rows):
            st = arrs[f'{lad}_{i}_bld'] < 0.5
            hi = arrs[f'{lad}_{i}_hi']
            a_in = float(np.abs(arrs[f'{lad}_{i}_lo'] - hi)[st].mean() * DB)
            a_rf = float(np.abs(arrs[f'{lad}_{i}_ref'] - hi)[st].mean() * DB)
            msg = f'   {lad} 第 {i + 1} 行: 现算 {a_in:.3f} / {a_rf:.3f}'
            if Mi is not None and M0 is not None:
                j = np.flatnonzero(Mi['idx'] == row['pair'])
                if j.size:
                    e_in, e_rf = pair_mae(Mi)[j[0]], pair_mae(M0)[j[0]]
                    ok = abs(e_in - a_in) < 0.01 and abs(e_rf - a_rf) < 0.01
                    msg += f'  存档 {e_in:.3f} / {e_rf:.3f}  {"一致" if ok else "不一致!! 请把报告发我"}'
            W(msg)


# ============================================================================ 图
def save(plt, fig, name, tif=False):
    base = os.path.join(OUT4, name)
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=600)
    if tif:
        fig.savefig(base + '.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    W(f'   已写入 {name}')


def fig3(plt, cdf):
    x = (np.arange(MA.NBIN) + 1) * MA.BIN
    fig, axes = plt.subplots(2, 2, figsize=(190 * MM, 105 * MM), sharex=True, sharey=True)
    W('\n[图 3] |误差| 超过 3 / 6 / 10 dB 的街道像素 % (种子 0 的直方图)')
    for c_, lad in enumerate(('L2', 'L3')):
        show = [(f'{lad}_identity', f"{LAD[lad]['lo']} ({TERMS['low']})", OK['blue'], '--'),
                ('geo_ours', TERMS['geo'], OK['grey'], ':'),
                (f'{lad}_ours', LAD[lad]['ref'], R_COL, '-')]
        for r_, (k, title) in enumerate(((3, 'all street pixels'), (2, 'multiply occluded street pixels'))):
            ax = axes[r_, c_]
            cc = {}
            for key, lab, col, ls in show:
                h = cdf[key][k].astype(np.float64)
                cc[key] = 1.0 - np.cumsum(h) / max(h.sum(), 1)
                ax.semilogy(x, np.maximum(cc[key], 1e-6), color=col, ls=ls, lw=1.0, label=lab)
                t = [100 * cc[key][int(round(v / MA.BIN)) - 1] for v in (3, 6, 10)]
                W(f"   {LAD[lad]['name']:<14} {title:<32} {lab:<34} {t[0]:7.3f} {t[1]:7.3f} {t[2]:7.3f}")
            g, r = cc['geo_ours'], cc[f'{lad}_ours']
            vis = (x <= 20) & (np.maximum(g, r) >= 1e-4)
            ok = bool(np.all(g[vis] > r[vis]))
            W(f"   -> 只用几何的曲线在 0-20 dB 内处处高于精修: {'是' if ok else '否 (4.2 节直接预测段的“（图 3）”要删)'}")
            ax.set_xlim(0, 20)
            ax.set_ylim(1e-4, 1.2)
            ax.set_title(f"{LAD[lad]['name']}: {title}", fontsize=7.5)
            if r_ == 1:
                ax.set_xlabel('absolute error x (dB)')
            if c_ == 0:
                ax.set_ylabel('fraction with |error| > x')
            if r_ == 0:
                ax.legend(loc='upper right', fontsize=6.5)
    fig.tight_layout()
    save(plt, fig, 'Fig3_tails')


def fig_qual(plt, arrs, rows, labels, lad, name):
    from matplotlib import colors as mcolors
    gain_cm = plt.get_cmap('viridis').copy()
    gain_cm.set_bad('0.85')
    err_cm = plt.get_cmap('magma').copy()
    err_cm.set_bad('0.85')
    titles = ['buildings and Tx', f"{LAD[lad]['lo']} (input)", LAD[lad]['ref'], 'IRT4HR (target)',
              '|input − target|', '|refined − target|']
    n = len(rows)
    fig, axes = plt.subplots(n, 6, figsize=(190 * MM, (36 * n + 8) * MM))
    axes = np.atleast_2d(axes)
    ims = [None] * 6
    W(f"\n[{name}] {LAD[lad]['name']}: 图上标的 MAE (街道像素, dB)")
    for i in range(n):
        lo = arrs[f'{lad}_{i}_lo'] * DB + FLOOR
        ref = arrs[f'{lad}_{i}_ref'] * DB + FLOOR
        hi = arrs[f'{lad}_{i}_hi'] * DB + FLOOR
        bld = arrs[f'{lad}_{i}_bld'] > 0.5
        ty, tx = arrs[f'{lad}_{i}_tx']
        st = ~bld
        e_in, e_ref = np.abs(lo - hi), np.abs(ref - hi)
        mae_in, mae_ref = float(e_in[st].mean()), float(e_ref[st].mean())
        axes[i, 0].imshow(np.where(bld, 0.0, 1.0), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axes[i, 0].plot([tx], [ty], marker='*', color=R_COL, ms=6, mec='black', mew=0.4)
        for c_, v in ((1, lo), (2, ref), (3, hi)):
            ims[c_] = axes[i, c_].imshow(np.ma.masked_where(bld, v), cmap=gain_cm, vmin=FLOOR, vmax=FLOOR + DB,
                                         interpolation='nearest')
        for c_, v in ((4, e_in), (5, e_ref)):
            ims[c_] = axes[i, c_].imshow(np.ma.masked_where(bld, v), cmap=err_cm,
                                         norm=mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=10), interpolation='nearest')
        axes[i, 4].set_xlabel(f'MAE {mae_in:.2f} dB', fontsize=6.5, labelpad=1)
        axes[i, 5].set_xlabel(f'MAE {mae_ref:.2f} dB', fontsize=6.5, labelpad=1)
        axes[i, 0].set_ylabel(labels[i], fontsize=6.5)
        dif = np.abs(ref - lo)[st]
        W(f"   第 {i + 1} 行 (对 {rows[i]['pair']}, 图 {rows[i]['map']}): 输入 {mae_in:.2f} -> 精修 {mae_ref:.2f}; "
          f"精修相对输入的改动: 平均 {dif.mean():.2f} dB, 99 分位 {np.percentile(dif, 99):.2f} dB, "
          f"改动超过 3 dB 的街道像素 {100 * (dif > 3).mean():.2f}%")
        for c_ in range(6):
            ax = axes[i, c_]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if i == 0:
                ax.set_title(titles[c_], fontsize=7)
    fig.subplots_adjust(left=0.07, right=0.90, wspace=0.04, hspace=0.12)
    cb1 = fig.colorbar(ims[3], cax=fig.add_axes([0.915, 0.53, 0.012, 0.36]))
    cb1.set_label('path gain (dB)', fontsize=6.5)
    cb2 = fig.colorbar(ims[5], cax=fig.add_axes([0.915, 0.10, 0.012, 0.36]), extend='max')
    cb2.set_label('absolute error (dB)', fontsize=6.5)
    cb2.set_ticks([0, 1, 2, 5, 10])
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=6, width=0.5, length=2)
        cb.outline.set_linewidth(0.5)
    save(plt, fig, name, tif=True)


# ============================================================================ 正文用到的数 (复核)
def numbers(R, S, emp):
    g = lambda lad, c, k=3: S[lad][c]['mae'][k] if c in S.get(lad, {}) else float('nan')
    W('\n[4.2 节用到的数]')
    for lad in ('L2', 'L3'):
        gi, gr = S[lad]['identity'], S[lad]['ours_x1f']
        W(f"   {LAD[lad]['name']}: MAE o=0 / o=1 / o>=2 / 全部   低阶档 {f4(gi['mae'])}   精修 {f4(gr['mae'])}")
        ti, tr = gi['tail']['10dB'], gr['tail']['10dB']
        W(f'      |误差|>10 dB 的街道像素 % (全部 / 多层遮挡): 低阶档 {ti[3]:.2f} / {ti[2]:.2f}   精修 {tr[3]:.2f} / {tr[2]:.2f}')
        c = gr['cov']['-127']
        W(f"      覆盖 (-127 dB): 低阶档漏判 {c['input_miss_%']:.2f}%, 其中被精修纠正 {c['repair_%']:.1f}%; "
          f"精修的误报 {c['pred_false_%']:.2f}% (低阶档自身 {c['input_false_%']:.2f}%); "
          f"覆盖错判 {c['input_wrong_%']:.2f}% -> {c['pred_wrong_%']:.2f}%")
        Mi, Ms = R.get(lad, 'identity', 0), R.get(lad, 'ours_x1f')
        n_all = Mi['C'][:, 3].sum()
        red = [(Mi['S'][:, k].sum() - np.mean([M['S'][:, k].sum() for M in Ms])) / n_all * DB for k in range(3)]
        W(f'      误差减少按层分解 (按面积加权, dB): o=0 {red[0]:+.3f}  o=1 {red[1]:+.3f}  o>=2 {red[2]:+.3f}; '
          f'遮挡街道占 {100 * (red[1] + red[2]) / sum(red):.1f}%')
        if lad == 'L2':
            W(f"      测试集多层遮挡占街道 {100 * Mi['C'][:, 2].sum() / n_all:.1f}%")
    W('   只用几何的预测器 (阶数阶梯) 覆盖错判 %: ' + '; '.join(
        f"{c} {S['L2'][c]['cov']['-127']['pred_wrong_%']:.2f}" for c in ('ours_x1f_np', 'pmnet_x1_np', 'wnet_x1_np')
        if c in S['L2']))
    for lab, args in (('精修 - IRT2HR', ('L2', 'ours_x1f', 'L2', 'identity')),
                      ('精修 - 只用几何的本文网络', ('L2', 'ours_x1f', 'L2', 'ours_x1f_np')),
                      ('精修 - 只用几何的 PMNet', ('L2', 'ours_x1f', 'L2', 'pmnet_x1_np')),
                      ('精修 - 旧 IRT2 (旧档)', ('L3', 'ours_x1f', 'L3', 'identity'))):
        t = R.test(*args)
        if t:
            W(f"   逐图 {lab:<22} {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]  p={t['p']:.2g}  "
              f"前者误差更低 {t['better']}/{t['n']}")

    W('\n[4.3 节用到的数] 精修收益 = 低阶档 MAE - 该网络采用两项设计时的 MAE (全部街道)')
    for lad in ('L2', 'L3'):
        idm, full = g(lad, 'identity'), g(lad, 'ours_x1f')
        for lab, abl, base in (('去掉 R2 (本文网络)', 'ours_x1', 'ours_x1f'), ('去掉 R1 (WNet)', 'wnet_x1', 'wnet_x1r'),
                               ('换成 WNet', 'wnet_x1r', 'ours_x1f'), ('换成 PMNet', 'pmnet_x1r', 'ours_x1f'),
                               ('G、D 降到 4 m', 'ours_x1f_g4m', 'ours_x1f')):
            if abl not in S[lad] or base not in S[lad]:
                continue
            d = g(lad, abl) - g(lad, base)
            W(f"   {lad} {lab:<16} 全部 {d:+.3f} dB = 该网络精修收益的 {100 * d / (idm - g(lad, base)):5.1f}% "
              f"(本文网络收益的 {100 * d / (idm - full):5.1f}%, 误差相对升高 {100 * d / g(lad, base):5.1f}%); "
              f"o=0 {g(lad, abl, 0) - g(lad, base, 0):+.3f}  o=1 {g(lad, abl, 1) - g(lad, base, 1):+.3f}  "
              f"o>=2 {g(lad, abl, 2) - g(lad, base, 2):+.3f}")
        for gc, rc in (('ours_x1f_np', 'ours_x1f'), ('pmnet_x1_np', 'pmnet_x1r'), ('wnet_x1_np', 'wnet_x1r')):
            if gc in S[lad] and rc in S[lad]:
                W(f'   {lad} 去掉低阶输入 ({rc:<9}) {g(lad, rc):.3f} -> {g(lad, gc):.3f} dB: 精修的 {g(lad, gc) / g(lad, rc):.2f} 倍, '
                  f'低阶档的 {g(lad, gc) / idm:.2f} 倍')

    W('\n[4.4 节用到的数] 少标签训练 (阶数阶梯; 收益保留率 = (IRT2HR - 该运行) / (IRT2HR - 完整训练))')
    idm, full = g('L2', 'identity'), g('L2', 'ours_x1f')
    for c, lab in (('ours_x1f_d2', '1/2'), ('ours_x1f_d4', '1/4'), ('ours_x1f_d8', '1/8'), ('ours_x1f_d16', '1/16')):
        if c not in S['L2']:
            continue
        t = R.test('L2', c, 'L2', 'ours_x1f')
        cov = S['L2'][c]['cov']['-127']['pred_wrong_%']
        s = (f'   {lab:>4} 训练图: MAE {g("L2", c):.3f} dB, 保留收益 {100 * (idm - g("L2", c)) / (idm - full):5.1f}%, '
             f'覆盖错判 {cov:.2f}%')
        if t:
            s += (f";  逐图 (该运行 - 完整训练) {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] p={t['p']:.2g}, "
                  f"该运行误差更低 {t['better']}/{t['n']}  -> {'持平' if t['lo'] <= 0 <= t['hi'] else '有差异'}")
        W(s)
    if emp:
        e = emp['full']
        W(f"\n[经验模型] MAE o=0 / o=1 / o>=2 / 全部 {f4(e['mae'])} dB;  RMSE {f4(e['rmse'])} dB;  "
          f"每图 {e['time_ms_per_map']:.1f} ms (CPU, 含遮挡层计算)")


# ============================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--code_dir', default=None)
    ap.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    ap.add_argument('--pairs', default=None, help='逗号分隔的三个测试对编号, 不按规则自动选行')
    a = ap.parse_args()
    T = MA.import_T()
    from run_batch4 import CFG
    if a.code_dir is None:
        a.code_dir = T.CODE_DIR
    add = getattr(T, 'add_code_dir', None)
    if add:
        add(a.code_dir)
    need(os.path.join(HERE, 'final_eval'))
    cdf = dict(np.load(need(os.path.join(MA.OUT, 'cdf.npz'))))
    os.makedirs(OUT4)
    W('=' * 100)
    W(f"make_figs4 汇总  {time.strftime('%Y-%m-%d %H:%M')}   输出 {OUT4}")
    W('=' * 100)

    R = Results(T, CFG, a)
    rows, labels = select_rows(R, a)
    arrs = run_rows(T, CFG, a, rows)
    check_rows(R, rows, arrs)

    plt = MA.style()
    jobs = [('图 3', lambda: fig3(plt, cdf)),
            ('图 4', lambda: fig_qual(plt, arrs, rows, labels, 'L2', 'Fig4_qual')),
            ('图 S2', lambda: fig_qual(plt, arrs, rows, [f'scene {i + 1}' for i in range(len(rows))], 'L3',
                                       'S2_qual_legacy'))]
    for lab, job in jobs:
        try:
            job()
        except Exception:
            FAILED.append(lab)
            W(f'!! {lab} 失败:\n' + traceback.format_exc())
    try:
        S = MA.load_summary()
        if S is None:
            W('\n(没有 final_eval2_summary.json, 跳过正文数字复核)')
        else:
            numbers(R, S, MA.jload('empirical.json'))
    except Exception:
        W('!! 正文数字复核出错 (图不受影响):\n' + traceback.format_exc())
    W('\n请看图: Fig4_qual.png 前两行 —— 建筑背后的功率是否补回、视距街道是否基本不变、修正是否在阴影边界处截止;'
      '\n        第三行 —— IRT2HR、精修结果、IRT4HR 三张地图是否几乎看不出差别。')
    with open(os.path.join(OUT4, 'figs4_report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(REP) + '\n')
    print(f'\n完成。输出在 {OUT4}')
    if FAILED:
        sys.exit(f'有图没画成: {FAILED}; 报告已写出, 请把上面的报错整段发我')


if __name__ == '__main__':
    main()
