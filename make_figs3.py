# -*- coding: utf-8 -*-
r"""
make_figs3.py —— 按 V1.1 正文术语重画正文图 1–5 与 3 张补充图          版本 v1 (2026-12-14)
=========================================================================================
放到:  D:\paper2\code_working\mycode20261126\make_figs3.py
依赖 (都已存在): make_assets.py, final_eval2_summary.json,
       paper_assets\latency.json  empirical.json  sec2.json  cdf.npz  qual_data.npz  qual_selection.json
运行 (只用 CPU, 约 1 分钟, 不碰 GPU):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe make_figs3.py

输出: paper_assets\v3_<日期_时间>\  (每次新建文件夹, 不覆盖任何已有文件)
  Fig1_pipeline   单栏 90 mm   流程 + 网络; R1 = 残差基底 (恒等跳连), R2 = 原生低档图进全分辨率支路
  Fig2_gap        140 mm       Δ 分层分布 + 有无路径的像素占比, 两条阶梯
  Fig3_tails      单栏         |误差| 超过 x 的街道像素比例, 阶数阶梯 (全部 / 多层遮挡)
  Fig4_qual       全宽 190 mm  定性对比, 阶数阶梯, 2 个场景 x 6 列
  Fig5_frontier   单栏         成本-精度前沿, 全部街道 MAE; 横向区间线 = 中等场景到复杂场景
  S_frontier_o2 / S_tails_legacy / S_qual_legacy    补充材料用
  每张图出 .pdf (矢量, 投稿用) 和 .png (600 dpi, 插 Word 用); 定性图另出 .tif
  figs3_report.txt  图上所有数字, 用来核对正文
术语: order ladder / legacy ladder, legacy IRT2, refinement, medium / complex scene, WNet (R1 + R2)
"""
import os, sys, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import make_assets as MA

MM, OK, DB, FLOOR = MA.MM, MA.OKABE, MA.DB, MA.FLOOR
R_COL = OK['verm']
LAD = {'L2': dict(name='order ladder', lo='IRT2HR', ref='IRT2HR + refinement'),
       'L3': dict(name='legacy ladder', lo='legacy IRT2', ref='legacy IRT2 + refinement')}
SCENE = {'A': 'medium scene', 'B': 'complex scene'}
OUT3 = os.path.join(MA.OUT, 'v3_' + time.strftime('%Y%m%d_%H%M%S'))


def need(path):
    if not os.path.exists(path):
        raise Exception(f'缺文件: {path}')
    return path


def save(plt, fig, name, tif=False):
    base = os.path.join(OUT3, name)
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=600)
    if tif:
        fig.savefig(base + '.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    print(f'   已写入 {name}', flush=True)


# ============================================================================ Fig. 1
def fig1(plt, qd, lat):
    from matplotlib.patches import FancyBboxPatch, Circle
    from matplotlib import colors as mcolors
    W, H = 90.0, 122.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    lo = qd['L2_0_lo'] * DB + FLOOR
    ref = qd['L2_0_ref'] * DB + FLOOR
    hi = qd['L2_0_hi'] * DB + FLOOR
    bld = qd['L2_0_bld'] > 0.5
    ty, tx = qd['L2_0_tx']
    yy, xx = np.mgrid[0:bld.shape[0], 0:bld.shape[1]]
    dist = np.sqrt((yy - ty) ** 2 + (xx - tx) ** 2)
    corr = ref - lo
    gain_cm = plt.get_cmap('viridis').copy()
    gain_cm.set_bad('0.85')
    corr_cm = plt.get_cmap('RdBu_r').copy()
    corr_cm.set_bad('0.85')

    def mk(v):
        return np.ma.masked_where(bld, v)

    def thumb(x, y, s, img, title, **kw):
        a = fig.add_axes([x / W, y / H, s / W, s / H])
        a.imshow(img, interpolation='nearest', **kw)
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_linewidth(0.5)
        ax.text(x + s / 2, y + s + 1.2, title, ha='center', va='bottom', fontsize=5.8)
        return a

    def box(x, y, w, h, title, lines, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.6,rounding_size=1.5', fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=6.3, weight='bold')
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y + h - 6.6 - 3.5 * i, t, ha='center', va='top', fontsize=5.6)

    def arrow(x0, y0, x1, y1, col='black', lw=0.7):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, mutation_scale=6, shrinkA=0, shrinkB=0))

    # 第 1 行: 三个输入
    s, ytop = 18.0, 96.0
    xs = (8.0, 36.0, 64.0)
    thumb(xs[0], ytop, s, mk(lo), r'low-tier map $m_{\mathrm{lo}}$ (IRT2HR)', cmap=gain_cm, vmin=FLOOR, vmax=FLOOR + DB)
    a = thumb(xs[1], ytop, s, np.where(bld, 0.0, 1.0), 'building mask $G$', cmap='gray', vmin=0, vmax=1)
    a.plot([tx], [ty], marker='*', color=R_COL, ms=4, mec='black', mew=0.3)
    thumb(xs[2], ytop, s, dist, 'distance map $D$', cmap='cividis_r')

    # 第 2 行: 两条支路
    yb, hb = 62.0, 24.0
    box(3.0, yb, 39.0, hb, r'Global path $\phi_{\mathrm{g}}$',
        [r'$[m_{\mathrm{lo}}, D, G]$ averaged to 64 × 64', 'EDSR baseline, 24 res. blocks',
         'bilinear ↑ to 256 × 256', 'receptive field ≈ 404 m'], fc='#EAF2FB', ec=OK['blue'])
    box(48.0, yb, 39.0, hb, r'Full-resolution path $\phi_{\ell}$',
        [r'$[G, D, m_{\mathrm{lo}}]$ at 256 × 256', 'two-level U-Net', 'receptive field ≈ 44 m',
         '1 m shadow boundaries'], fc='#FDF0E6', ec=OK['orange'])
    arrow(xs[0] + s / 2, ytop, 22.5, yb + hb + 0.8)
    arrow(xs[1] + s / 2 - 3, ytop, 30.0, yb + hb + 0.8, col='0.45', lw=0.5)
    arrow(xs[2] + s / 2 - 6, ytop, 36.0, yb + hb + 0.8, col='0.45', lw=0.5)
    arrow(xs[1] + s / 2 + 3, ytop, 62.0, yb + hb + 0.8)
    arrow(xs[2] + s / 2, ytop, 75.0, yb + hb + 0.8)
    arrow(xs[0] + s - 1, ytop + 2, 52.5, yb + hb + 0.8, col=R_COL, lw=1.0)
    ax.text(41.0, 92.0, 'R2', color=R_COL, fontsize=6.5, weight='bold', ha='center')

    # 第 3 行: 拼接与输出头
    yh = 48.0
    ax.add_patch(FancyBboxPatch((22.0, yh), 46.0, 7.0, boxstyle='round,pad=0.5,rounding_size=1.2',
                                fc='white', ec='0.3', lw=0.7))
    ax.text(45.0, yh + 3.5, r'concat  →  pixel-wise head $h_{\psi}$ (1 × 1 conv)', ha='center', va='center', fontsize=6)
    arrow(22.5, yb - 0.8, 34.0, yh + 7.6)
    arrow(67.5, yb - 0.8, 56.0, yh + 7.6)

    # 第 4 行: 修正量与 R1 恒等跳连
    yc, sc = 24.0, 17.0
    a = thumb(58.0, yc, sc, mk(corr), r'correction $r_{\theta}$ (dB)', cmap=corr_cm,
              norm=mcolors.TwoSlopeNorm(vmin=-5, vcenter=0, vmax=10))
    cax = fig.add_axes([(58.0 + sc + 1.2) / W, yc / H, 1.3 / W, sc / H])
    cb = fig.colorbar(a.images[0], cax=cax, ticks=[-5, 0, 5, 10])
    cb.ax.tick_params(labelsize=5, width=0.4, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    arrow(52.0, yh - 0.6, 64.0, yc + sc + 4.2)
    cx, cy = 40.0, yc + sc / 2
    ax.add_patch(Circle((cx, cy), 2.6, fc='white', ec='black', lw=0.7))
    ax.text(cx, cy, '+', ha='center', va='center', fontsize=8)
    arrow(58.0, cy, cx + 2.8, cy)
    ax.plot([xs[0] - 1.5, 2.0, 2.0, cx - 4.0], [ytop + s / 2, ytop + s / 2, cy, cy], color=R_COL, lw=1.0)
    arrow(cx - 4.2, cy, cx - 2.8, cy, col=R_COL, lw=1.0)
    ax.text(4.0, cy + 1.5, 'R1: residual base', color=R_COL, fontsize=5.8, weight='bold', ha='left', va='bottom')

    # 第 5 行: 输出与训练标签
    yo, so = 3.0, 15.0
    thumb(26.0, yo, so, mk(ref), 'refined map', cmap=gain_cm, vmin=FLOOR, vmax=FLOOR + DB)
    thumb(53.0, yo, so, mk(hi), 'IRT4HR (training label)', cmap=gain_cm, vmin=FLOOR, vmax=FLOOR + DB)
    arrow(cx, cy - 2.8, 33.5, yo + so + 4.2)
    ax.annotate('', xy=(53.0, yo + so / 2), xytext=(41.0, yo + so / 2),
                arrowprops=dict(arrowstyle='<->', color='0.35', lw=0.6, ls='--', mutation_scale=6))
    ax.text(47.0, yo + so / 2 + 1.0, 'loss', fontsize=5.4, color='0.35', ha='center', va='bottom')
    t_gpu = lat['models']['ours_x1f']['cuda']
    ax.text(3.0, 3.0, f'7.74 M parameters\n{t_gpu:.1f} ms per map (GPU)', fontsize=5.4, ha='left', va='bottom',
            color='0.25', linespacing=1.1)
    save(plt, fig, 'Fig1_pipeline')
    st = ~bld
    return [f'[Fig1] 场景 1 (阶数阶梯): 修正量在街道上的范围 {corr[st].min():.2f} 到 {corr[st].max():.2f} dB; '
            f'GPU {t_gpu:.1f} ms']


# ============================================================================ Fig. 2
def fig2(plt, s2):
    labels = ['o = 0', 'o = 1', 'o ≥ 2']
    cls_col = [('neither tier', '0.85'), ('only IRT4HR', OK['orange']), ('both tiers', OK['sky']),
               ('only the cheap tier', '0.45')]
    fig, axes = plt.subplots(2, 2, figsize=(140 * MM, 100 * MM), gridspec_kw={'width_ratios': [1.25, 1]})
    rep = ['[Fig2] Δ 刻画 (测试集 5600 对)']
    for r_, lad in enumerate(('L2', 'L3')):
        d = s2[lad]
        ax = axes[r_, 0]
        stats = [{'whislo': s['p5'], 'q1': s['p25'], 'med': s['p50'], 'q3': s['p75'], 'whishi': s['p95'],
                  'mean': s['mean'], 'label': labels[o]} for o, s in enumerate(d['strata'])]
        ax.bxp(stats, showmeans=True, showfliers=False, widths=0.45,
               boxprops=dict(linewidth=0.7), whiskerprops=dict(linewidth=0.7), capprops=dict(linewidth=0.7),
               medianprops=dict(color=R_COL, linewidth=0.9),
               meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=3.5))
        ax.axhline(0, color='0.5', lw=0.6)
        ax.set_ylabel('fidelity gap Δ (dB)')
        ax.set_title(f"({chr(97 + 2 * r_)}) {LAD[lad]['name']}: {LAD[lad]['lo']} → IRT4HR")
        ax = axes[r_, 1]
        cls = np.asarray(d['cls0'], np.float64)
        frac = 100 * cls / np.maximum(cls.sum(1, keepdims=True), 1)
        bottom = np.zeros(3)
        for ci, (lab, col) in enumerate(cls_col):
            ax.bar(range(3), frac[:, ci], bottom=bottom, color=col, edgecolor='black', linewidth=0.4,
                   width=0.6, label=lab)
            bottom = bottom + frac[:, ci]
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 100)
        ax.set_ylabel('share of street pixels (%)')
        ax.set_title(f"({chr(98 + 2 * r_)}) {LAD[lad]['name']}: path existence")
        b_share = 100 * cls[:, 1].sum() / max(cls.sum(), 1)
        rep.append(f"   {LAD[lad]['name']}: 面积% {[round(v, 1) for v in d['area_%']]}, "
                   f"平均Δ {[round(s['mean'], 2) for s in d['strata']]}, 平均|Δ| {[round(s['mabs'], 2) for s in d['strata']]}, "
                   f"只有 IRT4HR 有路径 {b_share:.2f}% (分层 {[round(v, 1) for v in frac[:, 1]]}), "
                   f"Spearman(|Δ|,o) {d['spearman_occ']:.3f}, (|Δ|,梯度) {d['spearman_grad']:.3f}")
    axes[1, 1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6)
    fig.tight_layout()
    save(plt, fig, 'Fig2_gap')
    return rep


# ============================================================================ Fig. 3 / 补充: 误差尾部
def tails(plt, cdf, lad, name):
    x = (np.arange(MA.NBIN) + 1) * MA.BIN
    show = [(f'{lad}_identity', f"{LAD[lad]['lo']} (cheap tier)", OK['blue'], '--', 1.0),
            ('geo_ours', 'geometry-only CNN (ours)', OK['grey'], ':', 1.0),
            (f'{lad}_wnet', 'WNet (R1 + R2)', OK['sky'], '-', 1.6),
            (f'{lad}_ours', 'ours (R1 + R2)', R_COL, '-', 0.9)]
    fig, axes = plt.subplots(2, 1, figsize=(90 * MM, 100 * MM), sharex=True)
    rep = [f"[{name}] {LAD[lad]['name']}: |误差| 超过 3 / 6 / 10 dB 的街道像素 % (种子 0 的直方图)"]
    for ax, (k, title) in zip(axes, ((3, 'all street pixels'), (2, 'multiply occluded street pixels'))):
        for key, lab, col, ls, lw in show:
            h = cdf[key][k].astype(np.float64)
            cc = 1.0 - np.cumsum(h) / max(h.sum(), 1)
            ax.semilogy(x, np.maximum(cc, 1e-6), color=col, ls=ls, lw=lw, label=lab)
            t = [100 * cc[int(round(v / MA.BIN)) - 1] for v in (3, 6, 10)]
            rep.append(f'   {title:<32} {lab:<28} {t[0]:6.2f} {t[1]:6.2f} {t[2]:6.2f}')
        ax.set_xlim(0, 20)
        ax.set_ylim(1e-4, 1.2)
        ax.set_ylabel('fraction with |error| > x')
        ax.set_title(f"{LAD[lad]['name']}: {title}", fontsize=7)
    axes[1].set_xlabel('absolute error x (dB)')
    axes[0].legend(loc='upper right', fontsize=5.8)
    fig.tight_layout()
    save(plt, fig, name)
    return rep


# ============================================================================ Fig. 4 / 补充: 定性对比
def qual(plt, qd, picks, lad, name):
    from matplotlib import colors as mcolors
    gain_cm = plt.get_cmap('viridis').copy()
    gain_cm.set_bad('0.85')
    err_cm = plt.get_cmap('magma').copy()
    err_cm.set_bad('0.85')
    titles = ['buildings and Tx', f"{LAD[lad]['lo']} (input)", LAD[lad]['ref'], 'IRT4HR (target)',
              '|input − target|', '|refined − target|']
    nrow = len(picks)
    fig, axes = plt.subplots(nrow, 6, figsize=(190 * MM, (36 * nrow + 8) * MM))
    axes = np.atleast_2d(axes)
    rep = [f"[{name}] {LAD[lad]['name']}"]
    ims = [None] * 6
    for i in range(nrow):
        lo = qd[f'{lad}_{i}_lo'] * DB + FLOOR
        ref = qd[f'{lad}_{i}_ref'] * DB + FLOOR
        hi = qd[f'{lad}_{i}_hi'] * DB + FLOOR
        bld = qd[f'{lad}_{i}_bld'] > 0.5
        ty, tx = qd[f'{lad}_{i}_tx']
        e_in, e_ref = np.abs(lo - hi), np.abs(ref - hi)
        st = ~bld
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
        pct = picks[i]['rule'].split(' at ')[1].replace(' percentile', '')
        axes[i, 0].set_ylabel(f'scene {i + 1}\n({pct} pct.)', fontsize=6.5)
        rep.append(f"   场景 {i + 1}: {picks[i]['rule']}, 测试对 {picks[i]['pair']} (图 {picks[i]['map']}): "
                   f"输入 MAE {mae_in:.2f} dB -> 精修 {mae_ref:.2f} dB")
        for c_ in range(6):
            a = axes[i, c_]
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            if i == 0:
                a.set_title(titles[c_], fontsize=7)
    fig.subplots_adjust(left=0.05, right=0.90, wspace=0.04, hspace=0.12)
    cb1 = fig.colorbar(ims[3], cax=fig.add_axes([0.915, 0.53, 0.012, 0.36]))
    cb1.set_label('path gain (dB)', fontsize=6.5)
    cb2 = fig.colorbar(ims[5], cax=fig.add_axes([0.915, 0.10, 0.012, 0.36]), extend='max')
    cb2.set_label('absolute error (dB)', fontsize=6.5)
    cb2.set_ticks([0, 1, 2, 5, 10])
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=6, width=0.5, length=2)
        cb.outline.set_linewidth(0.5)
    save(plt, fig, name, tif=True)
    return rep


# ============================================================================ Fig. 5 / 补充: 前沿
def frontier(plt, summ, lat, emp, k, name):
    ylab = 'MAE, all street pixels (dB)' if k == 3 else 'MAE, multiply occluded street pixels (dB)'
    geo = [(c, g) for c, g in summ['L3'].items() if c.endswith('_np')]
    gname, g = min(geo, key=lambda cg: cg[1]['mae'][k])
    gnet = {'ours_x1f_np': 'ours', 'pmnet_x1_np': 'PMNet', 'wnet_x1_np': 'WNet'}[gname]
    t_ref, t_geo = MA.net_latency_s('ours_x1f', summ, lat), MA.net_latency_s(gname, summ, lat)
    tA, tB = MA.scene_times('A'), MA.scene_times('B')
    te = emp['full']['time_ms_per_map'] / 1000.0
    r2, r3 = summ['L2']['ours_x1f'], summ['L3']['ours_x1f']
    pts = [('Empirical model', te, te, emp['full']['mae'][k], np.nan, 'emp'),
           (f'Geometry-only CNN ({gnet})', t_geo, t_geo, g['mae'][k], np.nan, 'net'),
           ('Legacy IRT2', tA['old2'], tB['old2'], summ['L3']['identity']['mae'][k], np.nan, 'sim'),
           ('Legacy IRT2 + refinement', tA['old2'] + t_ref, tB['old2'] + t_ref, r3['mae'][k], r3['mae_std'][k], 'ref'),
           ('IRT2HR', tA['t2'], tB['t2'], summ['L2']['identity']['mae'][k], np.nan, 'sim'),
           ('IRT2HR + refinement', tA['t2'] + t_ref, tB['t2'] + t_ref, r2['mae'][k], r2['mae_std'][k], 'ref'),
           ('IRT4HR (reference)', tA['t4'], tB['t4'], 0.0, np.nan, 'ref4')]
    sty = {'emp': dict(marker='^', mfc='white', mec=OK['green']), 'net': dict(marker='s', mfc='white', mec=OK['grey']),
           'sim': dict(marker='o', mfc='white', mec=OK['blue']), 'ref': dict(marker='o', mfc=R_COL, mec=R_COL),
           'ref4': dict(marker='*', mfc='black', mec='black')}
    pos = {'Empirical model': (0, 5, 'center', 'bottom'), 'Geometry-only': (6, 0, 'left', 'center'),
           'Legacy IRT2': (6, 0, 'left', 'center'), 'Legacy IRT2 + refinement': (-6, 3, 'right', 'bottom'),
           'IRT2HR': (6, 3, 'left', 'bottom'), 'IRT2HR + refinement': (-6, -3, 'right', 'top'),
           'IRT4HR (reference)': (0, 7, 'center', 'bottom')}
    fig, ax = plt.subplots(figsize=(90 * MM, 72 * MM))
    xy = {}
    rep = [f'[{name}] 纵轴 {ylab}; 时间: 仿真与经验模型 CPU, 网络 GPU; 区间 = 中等场景到复杂场景']
    for lab, a_, b_, y, e, kind in pts:
        xm = float(np.sqrt(a_ * b_))
        xy[lab] = (xm, y)
        if b_ > a_ * 1.01:
            ax.plot([a_, b_], [y, y], color=sty[kind]['mec'], lw=0.9, solid_capstyle='butt', zorder=2)
            ax.plot([a_, b_], [y, y], ls='none', marker='|', ms=4, mew=0.8, color=sty[kind]['mec'], zorder=2)
        ax.errorbar(xm, y, yerr=None if e != e else e, ls='none', ms=4.5 if kind != 'ref4' else 7.5, capsize=1.5,
                    elinewidth=0.6, mew=0.8, color=sty[kind]['mec'], zorder=3, **sty[kind])
        key = 'Geometry-only' if lab.startswith('Geometry-only') else lab
        dx, dy, ha, va = pos[key]
        ax.annotate(f'{lab}\n{y:.2f} dB', (xm, y), textcoords='offset points', xytext=(dx, dy), ha=ha, va=va,
                    fontsize=5.5, linespacing=1.0)
        rep.append(f'   {lab:<28} 中等 {a_:9.3f} s  复杂 {b_:9.3f} s  MAE {y:6.3f} dB  '
                   f'相对 IRT4HR 便宜 {tA["t4"] / a_:7.1f}x / {tB["t4"] / b_:7.1f}x')
    for k1, k2 in (('Legacy IRT2', 'Legacy IRT2 + refinement'), ('IRT2HR', 'IRT2HR + refinement')):
        ax.annotate('', xy=xy[k2], xytext=xy[k1],
                    arrowprops=dict(arrowstyle='->', color=R_COL, lw=0.8, shrinkA=3.5, shrinkB=3.5), zorder=1)
    sA, sB = tA['t4'] / (tA['t2'] + t_ref), tB['t4'] / (tB['t2'] + t_ref)
    ax.text(0.98, 0.97, f'IRT2HR + refinement: {sA:.1f}–{sB:.0f}× cheaper than IRT4HR\n'
                        f'bars: medium → complex scene', transform=ax.transAxes, ha='right', va='top', fontsize=5.6)
    ax.set_xscale('log')
    ax.set_xlim(3e-3, 5e2)
    ymax = max(p[3] for p in pts)
    ax.set_ylim(-0.05 * ymax, ymax * 1.22)
    ax.set_xlabel('computation time per map (s)')
    ax.set_ylabel(ylab)
    fig.tight_layout()
    save(plt, fig, name)
    return rep


# ============================================================================ 主流程
def main():
    plt = MA.style()
    need(os.path.join(HERE, 'final_eval2_summary.json'))
    summ = MA.load_summary()
    lat = json.load(open(need(os.path.join(MA.OUT, 'latency.json')), encoding='utf-8'))
    emp = json.load(open(need(os.path.join(MA.OUT, 'empirical.json')), encoding='utf-8'))
    s2 = json.load(open(need(os.path.join(MA.OUT, 'sec2.json')), encoding='utf-8'))
    picks = json.load(open(need(os.path.join(MA.OUT, 'qual_selection.json')), encoding='utf-8'))
    cdf = dict(np.load(need(os.path.join(MA.OUT, 'cdf.npz'))))
    qd = dict(np.load(need(os.path.join(MA.OUT, 'qual_data.npz'))))
    os.makedirs(OUT3)
    print(f'输出文件夹 {OUT3}', flush=True)

    rep = ['=' * 90, 'make_figs3 汇总  ' + time.strftime('%Y-%m-%d %H:%M'), '=' * 90]
    rep += fig1(plt, qd, lat)
    rep += fig2(plt, s2)
    rep += tails(plt, cdf, 'L2', 'Fig3_tails')
    rep += qual(plt, qd, picks, 'L2', 'Fig4_qual')
    rep += frontier(plt, summ, lat, emp, 3, 'Fig5_frontier')
    rep += frontier(plt, summ, lat, emp, 2, 'S_frontier_o2')
    rep += tails(plt, cdf, 'L3', 'S_tails_legacy')
    rep += qual(plt, qd, picks, 'L3', 'S_qual_legacy')
    rep.append(f"\n[经验模型] 每图 {emp['full']['time_ms_per_map']:.1f} ms (CPU, 含遮挡层计算); "
               f"MAE o=0/1/>=2/全部 {[round(v, 2) for v in emp['full']['mae']]}")
    rep.append(f"[推理时间] " + '; '.join(f"{v['label']} GPU {v.get('cuda', float('nan')):.1f} / CPU {v.get('cpu', float('nan')):.1f} ms"
                                       for v in lat['models'].values()))
    with open(os.path.join(OUT3, 'figs3_report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    print('\n'.join(rep))
    print(f'\n完成。输出在 {OUT3}')


if __name__ == '__main__':
    main()
