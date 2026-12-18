# -*- coding: utf-8 -*-
r"""
make_figs5.py —— V1.48 通稿前的图件补丁: 重出图 1、图 2、图 5、图 6 与补充材料图 S1, 并读出本机 CPU 型号
版本 v1 (2026-12-17)
====================================================================================================
放到:  D:\paper2\code_working\mycode20261126\make_figs5.py   (与 make_assets.py 同目录)
依赖 (都已存在, 只读, 不改任何旧文件; 不导入 torch, 不碰 GPU, GPU 在训练也可以跑):
  make_assets.py                                  绘图风格、常量、WinProp 实测时间
  final_eval2_summary.json                        各方法分层 MAE                      -> 图 5、图 S1、图 6
  paper_assets\latency.json                       网络推理时间与计时平台标识           -> 图 5、图 S1、cpu
  paper_assets\empirical.json                     经验模型 MAE 与耗时                  -> 图 5、图 S1
  paper_assets\sec2_train_<时间>\sec2_train.json   训练图上的差距统计 (取最新一个非 smoke 的)       -> 图 1
  paper_assets\v4_<时间>\qual4_data.npz 与 qual4_selection.json   新图 4 的三行 (取第一行)   -> 图 2
运行 (PowerShell, 只用 CPU, 约半分钟):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe make_figs5.py
可选:  --v4dir <v4 文件夹>   --sec2 <sec2_train.json 的路径>   --stages fig1,fig2,fig5,figS1,fig6,cpu

做什么 (图号按 V1.48: 原图 2 改为图 1, 原结构图改为图 2):
  fig1   图 1 (差距统计): 图例 "only the cheap tier" 改为 "only the low tier", 其余与旧图相同
  fig2   图 2 (流程与网络结构): "low-tier map" 改 "low-order map", "path" 改 "branch", R2 标出名称;
         示意小图改用新图 4 第一行的场景 (旧图取的是旧图 4 第一行, 新图 4 里已经没有这个场景);
         左下角 "7.74 M parameters / 8.8 ms per map" 删去 (与表 3 重复; 要保留, 把 FIG2_NOTE 改成 True)
  fig5   图 5 (成本-精度前沿, 全部街道): 删去点旁的 MAE、右上角的加速比和 "bars" 说明 (分别与表 2、
         正文、图注重复); 横轴改为 cost per map (对应"单张成本"); "Geometry-only CNN" 改为
         "Geometry-only predictor"; 点的标签自动避让, 不再相互压住
  figS1  补充材料图 S1 (同上, 纵轴为多层遮挡街道)
  fig6   图 6 (标签效率): 单独重出 (原图是从上下两格的旧图裁下的上半格, 缺横轴标题), 不印图题,
         图例改名并去掉 dB 值, 图例位置自动避开曲线和百分比标注
  cpu    从系统注册表读出本机 CPU 全名, 并与 latency.json 记录的 CPU 标识比对 (4.4 节计时段用)

输出: paper_assets\v5_<日期_时间>\   (新建文件夹, 不覆盖任何已有文件)
  Fig1_gap / Fig2_pipeline / Fig5_frontier / Fig6_labels / FigS1_frontier_o2
      各出 .pdf (矢量, 字体嵌入, 投稿用) 和 .png (600 dpi, 插 Word 用)
  figs5_report.txt     报告 (发给我): 图上用到的数, 以及与正文、表 2 逐项比对的 [核对] 行
  figs5_numbers.json   同上, 机器可读
英文叫法全部集中在 TERMS 里, 英文稿定名后只改这一处。

改动记录:
  v1 2026-12-17  新建。对应《第五节半定稿版》之后列出的通稿前图件清单。
"""
import os, sys, json, time, math, argparse, platform, subprocess, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
try:
    import make_assets as MA
except ModuleNotFoundError:
    sys.exit('找不到 make_assets.py: 请把本脚本和它放在同一个文件夹 ' + HERE)

MM, OK, DB, FLOOR = MA.MM, MA.OKABE, MA.DB, MA.FLOOR
R_COL = OK['verm']
FIG2_NOTE = False                      # True: 图 2 左下角保留参数量与 GPU 推理时间 (与表 3 重复)

# ---------------------------------------------------------------- 英文叫法 (英文稿定名后只改这里)
TERMS = {
    'low_map': r'low-order map $m_{\mathrm{lo}}$ (IRT2HR)', 'mask': 'building mask $G$', 'dist': 'distance map $D$',
    'gbranch': r'Global branch $\phi_{\mathrm{g}}$', 'fbranch': r'Full-resolution branch $\phi_{\ell}$',
    'r1': 'R1: residual base', 'r2': 'R2: native-resolution input',
    'corr': r'correction $r_{\theta}$ (dB)', 'refined': 'refined map', 'label': 'IRT4HR (training label)',
    'cls': ('neither tier', 'only IRT4HR', 'both tiers', 'only the low tier'),
    'ladder': {'L2': ('order ladder', 'IRT2HR'), 'L3': ('legacy ladder', 'legacy IRT2')},
    'emp': 'Empirical model', 'geo': 'Geometry-only predictor ({net})', 'old2': 'Legacy IRT2',
    'old2_ref': 'Legacy IRT2 + refinement', 't2': 'IRT2HR', 't2_ref': 'IRT2HR + refinement',
    't4': 'IRT4HR (reference)',
    'x_cost': 'cost per map (s)', 'y_all': 'MAE, all street pixels (dB)',
    'y_o2': 'MAE, multiply occluded street pixels (dB)',
    'f6_ref': 'refinement', 'f6_id': 'IRT2HR', 'f6_full': 'full training', 'f6_x': 'fraction of training maps',
}
GEO_NET = {'ours_x1f_np': 'ours', 'pmnet_x1_np': 'PMNet', 'wnet_x1_np': 'WNet'}
FRAC_CFGS = [('ours_x1f', 1), ('ours_x1f_d2', 2), ('ours_x1f_d4', 4), ('ours_x1f_d8', 8), ('ours_x1f_d16', 16)]

# ---------------------------------------------------------------- 正文与表 2 里的数, 用来核对数据没读错
EXPECT_SEC2 = dict(area=(28.4, 22.2, 49.4), los_mabs_L2=0.20, sp_occ_L2=0.48, sp_grad_L2=0.16,
                   only_hi_L2=3.44, only_hi_L3=23.70, only_hi_L3_o2=41.3)
EXPECT_F5 = {3: dict(emp=3.64, geo=1.365, old2=4.357, old2_ref=0.880, t2=0.873, t2_ref=0.412),
             2: dict(emp=7.11, geo=2.531, old2=9.123, old2_ref=1.760, t2=1.934, t2_ref=0.872)}
EXPECT_GEO = {3: 'ours', 2: 'PMNet'}
EXPECT_SPEED = {'t2_ref': ('8.3', '23'), 'old2_ref': ('11', '52')}     # 正文: 八分之一到二十三分之一, 十一到五十二
EXPECT_F6 = {16: (0.494, 82.0), 8: (0.464, 89.0), 4: (0.433, 95.0), 2: (0.411, None)}

CHK = {'n': 0, 'bad': 0}
NUM = {}


def P(*x):
    print(*x, flush=True)


def need(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'缺文件: {path}')
    return path


def chk(rep, label, got, exp, tol, fmt='{:.3f}'):
    ok = (got is not None) and (exp is not None) and np.isfinite(got) and abs(got - exp) <= tol + 1e-12
    CHK['n'] += 1
    CHK['bad'] += 0 if ok else 1
    g = 'n/a' if got is None or not np.isfinite(got) else fmt.format(got)
    rep.append(f'   [核对] {label:<46} {g:>8}   正文/表 {exp}   {"一致" if ok else "不一致"}')
    return ok


def chk_text(rep, label, got, exp):
    ok = str(got) == str(exp)
    CHK['n'] += 1
    CHK['bad'] += 0 if ok else 1
    rep.append(f'   [核对] {label:<46} {str(got):>8}   正文 {exp}   {"一致" if ok else "不一致"}')
    return ok


def save(plt, fig, out_dir, name, rep):
    base = os.path.join(out_dir, name)
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=600)
    plt.close(fig)
    rep.append(f'   已写入 {name}.pdf / .png')


def rel(p):
    try:
        return os.path.relpath(p, HERE)
    except ValueError:
        return p


def latest_dir(prefix, must, exclude=None):
    if not os.path.isdir(MA.OUT):
        return None
    c = [d for d in sorted(os.listdir(MA.OUT)) if d.startswith(prefix) and os.path.isdir(os.path.join(MA.OUT, d))
         and (exclude is None or exclude not in d) and all(os.path.exists(os.path.join(MA.OUT, d, m)) for m in must)]
    return os.path.join(MA.OUT, c[-1]) if c else None


# ============================================================================ 避让: 文字框不压线、不压点、不出框
def _dense(pts_disp, step=1.5):
    """display 坐标下的折线加密成点"""
    out = []
    for a, b in zip(pts_disp[:-1], pts_disp[1:]):
        n = max(2, int(np.hypot(*(b - a)) / step) + 1)
        t = np.linspace(0, 1, n)[:, None]
        out.append(a[None] * (1 - t) + b[None] * t)
    return np.vstack(out) if out else np.zeros((0, 2))


def _hits(bb, rects, pts, pad=1.5):
    x0, x1, y0, y1 = bb.x0 - pad, bb.x1 + pad, bb.y0 - pad, bb.y1 + pad
    for r in rects:
        if not (r.x1 < x0 or r.x0 > x1 or r.y1 < y0 or r.y0 > y1):
            return True
    if len(pts):
        if ((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)).any():
            return True
    return False


def _inside(bb, axbb, m=1.0):
    return bb.x0 >= axbb.x0 + m and bb.x1 <= axbb.x1 - m and bb.y0 >= axbb.y0 + m and bb.y1 <= axbb.y1 - m


# ============================================================================ 图 1: 差距统计
def stage_fig1(plt, out_dir, rep, a):
    path = a.sec2 or (lambda d: os.path.join(d, 'sec2_train.json') if d else None)(
        latest_dir('sec2_train_', ['sec2_train.json'], exclude='smoke'))
    if not path:
        raise FileNotFoundError('paper_assets 下找不到 sec2_train_<时间>\\sec2_train.json (可用 --sec2 指定)')
    s2 = json.load(open(need(path), encoding='utf-8'))
    rep.append(f'\n[图 1] 差距统计 (训练图), 数据: {rel(path)}')
    labels = ['o = 0', 'o = 1', 'o ≥ 2']
    cls_col = list(zip(TERMS['cls'], ['0.85', OK['orange'], OK['sky'], '0.45']))
    fig, axes = plt.subplots(2, 2, figsize=(140 * MM, 100 * MM), gridspec_kw={'width_ratios': [1.25, 1]})
    nums = {}
    for r_, lad in enumerate(('L2', 'L3')):
        d = s2[lad]
        lname, lo = TERMS['ladder'][lad]
        ax = axes[r_, 0]
        stats = [{'whislo': s['p5'], 'q1': s['p25'], 'med': s['p50'], 'q3': s['p75'], 'whishi': s['p95'],
                  'mean': s['mean'], 'label': labels[o]} for o, s in enumerate(d['strata'])]
        ax.bxp(stats, showmeans=True, showfliers=False, widths=0.45,
               boxprops=dict(linewidth=0.7), whiskerprops=dict(linewidth=0.7), capprops=dict(linewidth=0.7),
               medianprops=dict(color=R_COL, linewidth=0.9),
               meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=3.5))
        ax.axhline(0, color='0.5', lw=0.6)
        ax.set_ylabel('fidelity gap Δ (dB)')
        ax.set_title(f"({chr(97 + 2 * r_)}) {lname}: {lo} → IRT4HR")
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
        ax.set_title(f"({chr(98 + 2 * r_)}) {lname}: path existence")
        only_hi = 100 * cls[:, 1].sum() / max(cls.sum(), 1)
        nums[lad] = dict(area=d.get('area_%'), mabs=[s.get('mabs') for s in d['strata']],
                         mean=[s.get('mean') for s in d['strata']], only_hi=only_hi,
                         only_hi_strata=frac[:, 1].tolist(), sp_occ=d.get('spearman_occ'),
                         sp_grad=d.get('spearman_grad'))
        rep.append(f"   {lname}: 面积% {d.get('area_%')}, 平均|Δ| {[round(v, 2) for v in nums[lad]['mabs']]}, "
                   f"只有 IRT4HR 有路径 {only_hi:.2f}% (分层 {[round(float(v), 1) for v in frac[:, 1]]}), "
                   f"Spearman(|Δ|,o) {d.get('spearman_occ')}, (|Δ|,梯度) {d.get('spearman_grad')}")
    axes[1, 1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6)
    fig.tight_layout()
    save(plt, fig, out_dir, 'Fig1_gap', rep)
    rep.append(f"   图例: {' / '.join(TERMS['cls'])}")
    e, n2, n3 = EXPECT_SEC2, nums['L2'], nums['L3']
    if n2['area']:
        for o in range(3):
            chk(rep, f'街道面积占比 o 层 {o} (%)', float(n2['area'][o]), e['area'][o], 0.051, '{:.1f}')
    chk(rep, '阶数阶梯 视距街道平均 |Δ| (dB)', float(n2['mabs'][0]), e['los_mabs_L2'], 0.0051, '{:.2f}')
    if n2['sp_occ'] is not None:
        chk(rep, '阶数阶梯 Spearman(|Δ|, 遮挡深度)', float(n2['sp_occ']), e['sp_occ_L2'], 0.0051, '{:.2f}')
    if n2['sp_grad'] is not None:
        chk(rep, '阶数阶梯 Spearman(|Δ|, 梯度)', float(n2['sp_grad']), e['sp_grad_L2'], 0.0051, '{:.2f}')
    chk(rep, '阶数阶梯 只有 IRT4HR 有路径 (%)', n2['only_hi'], e['only_hi_L2'], 0.0051, '{:.2f}')
    chk(rep, '旧档阶梯 只有 IRT4HR 有路径 (%)', n3['only_hi'], e['only_hi_L3'], 0.0051, '{:.2f}')
    chk(rep, '旧档阶梯 多层遮挡中只有 IRT4HR 有路径 (%)', n3['only_hi_strata'][2], e['only_hi_L3_o2'], 0.051, '{:.1f}')
    NUM['fig1'] = dict(source=path, **nums)


# ============================================================================ 图 2: 流程与网络结构
def stage_fig2(plt, out_dir, rep, a, lat):
    from matplotlib.patches import FancyBboxPatch, Circle
    from matplotlib import colors as mcolors
    v4 = a.v4dir or latest_dir('v4_', ['qual4_data.npz', 'qual4_selection.json'])
    if not v4:
        raise FileNotFoundError('paper_assets 下找不到含 qual4_data.npz 的 v4_<时间> 文件夹 (可用 --v4dir 指定)')
    qd = dict(np.load(need(os.path.join(v4, 'qual4_data.npz'))))
    sel = json.load(open(need(os.path.join(v4, 'qual4_selection.json')), encoding='utf-8'))
    row1 = sel[0] if isinstance(sel, list) else sel['rows'][0]
    rep.append(f"\n[图 2] 示意小图取新图 4 第一行: {rel(v4)}  测试对 {row1.get('pair')}, "
               f"城区地图 {row1.get('map')}  ({row1.get('rule')})")

    W, H = 90.0, 128.0                      # 比旧图高 6 mm: 输入行上移, 给 R2 的名称留出位置
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    lo = qd['L2_0_lo'] * DB + FLOOR
    ref = qd['L2_0_ref'] * DB + FLOOR
    hi = qd['L2_0_hi'] * DB + FLOOR
    bld = qd['L2_0_bld'] > 0.5
    ty, tx = [float(v) for v in qd['L2_0_tx']]
    st = ~bld
    mae_lo, mae_ref = float(np.abs(lo - hi)[st].mean()), float(np.abs(ref - hi)[st].mean())
    yy, xx = np.mgrid[0:bld.shape[0], 0:bld.shape[1]]
    dist = np.sqrt((yy - ty) ** 2 + (xx - tx) ** 2)
    corr = ref - lo
    c_hi = float(np.percentile(corr[st], 99.5))
    c_lo = float(np.percentile(corr[st], 0.5))
    vmax = max(10.0, 5.0 * math.ceil(c_hi / 5.0))
    vmin = min(-5.0, -5.0 * math.ceil(-c_lo / 5.0))
    gain_cm = plt.get_cmap('viridis').copy()
    gain_cm.set_bad('0.85')
    corr_cm = plt.get_cmap('RdBu_r').copy()
    corr_cm.set_bad('0.85')

    def mk(v):
        return np.ma.masked_where(bld, v)

    def thumb(x, y, s, img, title, **kw):
        b = fig.add_axes([x / W, y / H, s / W, s / H])
        b.imshow(img, interpolation='nearest', **kw)
        b.set_xticks([])
        b.set_yticks([])
        b.grid(False)
        for sp in b.spines.values():
            sp.set_linewidth(0.5)
        ax.text(x + s / 2, y + s + 1.2, title, ha='center', va='bottom', fontsize=5.8)
        return b

    def box(x, y, w, h, title, lines, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.6,rounding_size=1.5', fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=6.3, weight='bold')
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y + h - 6.6 - 3.5 * i, t, ha='center', va='top', fontsize=5.6)

    def arrow(x0, y0, x1, y1, col='black', lw=0.7):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, mutation_scale=6, shrinkA=0, shrinkB=0))

    # 第 1 行: 三个输入
    s, ytop = 18.0, 102.0
    xs = (8.0, 36.0, 64.0)
    thumb(xs[0], ytop, s, mk(lo), TERMS['low_map'], cmap=gain_cm, vmin=FLOOR, vmax=FLOOR + DB)
    b = thumb(xs[1], ytop, s, np.where(bld, 0.0, 1.0), TERMS['mask'], cmap='gray', vmin=0, vmax=1)
    b.plot([tx], [ty], marker='*', color=R_COL, ms=4, mec='black', mew=0.3)
    thumb(xs[2], ytop, s, dist, TERMS['dist'], cmap='cividis_r')

    # 第 2 行: 两条支路
    yb, hb = 62.0, 24.0
    box(3.0, yb, 39.0, hb, TERMS['gbranch'],
        [r'$[m_{\mathrm{lo}}, D, G]$ averaged to 64 × 64', 'EDSR baseline, 24 res. blocks',
         'bilinear ↑ to 256 × 256', 'receptive field ≈ 404 m'], fc='#EAF2FB', ec=OK['blue'])
    box(48.0, yb, 39.0, hb, TERMS['fbranch'],
        [r'$[G, D, m_{\mathrm{lo}}]$ at 256 × 256', 'two-level U-Net', 'receptive field ≈ 44 m',
         '1 m shadow boundaries'], fc='#FDF0E6', ec=OK['orange'])
    arrow(xs[0] + s / 2, ytop, 22.5, yb + hb + 0.8)
    arrow(xs[1] + s / 2 - 3, ytop, 30.0, yb + hb + 0.8, col='0.45', lw=0.5)
    arrow(xs[2] + s / 2 - 6, ytop, 36.0, yb + hb + 0.8, col='0.45', lw=0.5)
    arrow(xs[1] + s / 2 + 3, ytop, 62.0, yb + hb + 0.8)
    arrow(xs[2] + s / 2, ytop, 75.0, yb + hb + 0.8)
    p0, p1 = np.array([xs[0] + s - 1, ytop + 2]), np.array([52.5, yb + hb + 0.8])
    arrow(*p0, *p1, col=R_COL, lw=1.0)
    # R2 的名称沿箭头写在线的上方, 白底, 以免和细的灰箭头混在一起
    dvec = p1 - p0
    ang = math.degrees(math.atan2(dvec[1], dvec[0]))
    nvec = np.array([-dvec[1], dvec[0]]) / np.hypot(*dvec)
    anchor = p0 + 0.58 * dvec + 0.7 * nvec
    ax.text(anchor[0], anchor[1], TERMS['r2'], color=R_COL, fontsize=5.6, weight='bold', rotation=ang,
            rotation_mode='anchor', ha='center', va='bottom',
            bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))

    # 第 3 行: 拼接与输出头
    yh = 48.0
    ax.add_patch(FancyBboxPatch((22.0, yh), 46.0, 7.0, boxstyle='round,pad=0.5,rounding_size=1.2',
                                fc='white', ec='0.3', lw=0.7))
    ax.text(45.0, yh + 3.5, r'concat  →  pixel-wise head $h_{\psi}$ (1 × 1 conv)', ha='center', va='center',
            fontsize=6)
    arrow(22.5, yb - 0.8, 34.0, yh + 7.6)
    arrow(67.5, yb - 0.8, 56.0, yh + 7.6)

    # 第 4 行: 修正量与 R1 恒等跳连
    yc, sc = 24.0, 17.0
    b = thumb(58.0, yc, sc, mk(corr), TERMS['corr'], cmap=corr_cm,
              norm=mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax))
    cax = fig.add_axes([(58.0 + sc + 1.2) / W, yc / H, 1.3 / W, sc / H])
    ticks = [t for t in range(int(vmin), int(vmax) + 1, 5)]
    cb = fig.colorbar(b.images[0], cax=cax, ticks=ticks)
    cb.ax.tick_params(labelsize=5, width=0.4, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    arrow(52.0, yh - 0.6, 64.0, yc + sc + 4.2)
    cx, cy = 40.0, yc + sc / 2
    ax.add_patch(Circle((cx, cy), 2.6, fc='white', ec='black', lw=0.7))
    ax.text(cx, cy, '+', ha='center', va='center', fontsize=8)
    arrow(58.0, cy, cx + 2.8, cy)
    ax.plot([xs[0] - 1.5, 2.0, 2.0, cx - 4.0], [ytop + s / 2, ytop + s / 2, cy, cy], color=R_COL, lw=1.0)
    arrow(cx - 4.2, cy, cx - 2.8, cy, col=R_COL, lw=1.0)
    ax.text(4.0, cy + 1.5, TERMS['r1'], color=R_COL, fontsize=5.8, weight='bold', ha='left', va='bottom')

    # 第 5 行: 输出与训练标签
    yo, so = 3.0, 15.0
    thumb(26.0, yo, so, mk(ref), TERMS['refined'], cmap=gain_cm, vmin=FLOOR, vmax=FLOOR + DB)
    thumb(53.0, yo, so, mk(hi), TERMS['label'], cmap=gain_cm, vmin=FLOOR, vmax=FLOOR + DB)
    arrow(cx, cy - 2.8, 33.5, yo + so + 4.2)
    ax.annotate('', xy=(53.0, yo + so / 2), xytext=(41.0, yo + so / 2),
                arrowprops=dict(arrowstyle='<->', color='0.35', lw=0.6, ls='--', mutation_scale=6))
    ax.text(47.0, yo + so / 2 + 1.0, 'loss', fontsize=5.4, color='0.35', ha='center', va='bottom')
    if FIG2_NOTE:
        t_gpu = lat['models']['ours_x1f']['cuda']
        ax.text(3.0, 3.0, f'7.74 M parameters\n{t_gpu:.1f} ms per map (GPU)', fontsize=5.4, ha='left',
                va='bottom', color='0.25', linespacing=1.1)
    save(plt, fig, out_dir, 'Fig2_pipeline', rep)
    rep.append(f'   这一场景的街道 MAE: IRT2HR {mae_lo:.3f} dB -> 精修 (种子 0) {mae_ref:.3f} dB; '
               f'修正量 0.5%-99.5% 分位 {c_lo:.2f} 到 {c_hi:.2f} dB, 色标取 {vmin:.0f} 到 {vmax:.0f} dB')
    if 'irt2hr_mae' in row1:
        chk(rep, '图 2 场景 = 新图 4 第一行 (IRT2HR MAE, dB)', mae_lo, round(float(row1['irt2hr_mae']), 3), 0.02)
    if 'refined_seed0_mae' in row1:
        chk(rep, '图 2 场景 = 新图 4 第一行 (精修 MAE, dB)', mae_ref, round(float(row1['refined_seed0_mae']), 3), 0.02)
    rep.append('   图注相应改为: ……一次低阶射线追踪仿真 (此处为 IRT2HR, 即图 4 第一行的场景) 给出低阶地图……')
    NUM['fig2'] = dict(v4dir=v4, row1=row1, mae_lo=mae_lo, mae_ref=mae_ref, corr_range=[c_lo, c_hi],
                       cbar=[vmin, vmax])


# ============================================================================ 图 5 / 图 S1: 成本-精度前沿
PREF = {'emp': [(0, 6, 'center', 'bottom'), (0, -6, 'center', 'top')],
        'geo': [(7, 0, 'left', 'center'), (0, 6, 'center', 'bottom'), (0, -6, 'center', 'top')],
        'old2': [(7, 0, 'left', 'center'), (7, 3, 'left', 'bottom')],
        'old2_ref': [(-7, 2, 'right', 'bottom'), (-7, 0, 'right', 'center'), (-7, -2, 'right', 'top')],
        't2': [(7, 2, 'left', 'bottom'), (7, 0, 'left', 'center')],
        't2_ref': [(-7, -2, 'right', 'top'), (7, -3, 'left', 'top'), (0, -7, 'center', 'top')],
        't4': [(0, 7, 'center', 'bottom'), (0, -7, 'center', 'top')]}
GENERIC = [(7, 0, 'left', 'center'), (-7, 0, 'right', 'center'), (0, 7, 'center', 'bottom'),
           (0, -7, 'center', 'top'), (7, 5, 'left', 'bottom'), (-7, 5, 'right', 'bottom'),
           (7, -5, 'left', 'top'), (-7, -5, 'right', 'top'), (12, 0, 'left', 'center'),
           (-12, 0, 'right', 'center'), (0, 12, 'center', 'bottom'), (0, -12, 'center', 'top'),
           (14, 8, 'left', 'bottom'), (-14, 8, 'right', 'bottom'), (14, -8, 'left', 'top'), (-14, -8, 'right', 'top')]


def stage_frontier(plt, out_dir, rep, summ, lat, emp, k, name):
    from matplotlib.transforms import Bbox
    ylab = TERMS['y_all'] if k == 3 else TERMS['y_o2']
    geo = [(c, g) for c, g in summ['L3'].items() if c.endswith('_np')]
    gname, g = min(geo, key=lambda cg: cg[1]['mae'][k])
    gnet = GEO_NET.get(gname, gname)
    t_ref, t_geo = MA.net_latency_s('ours_x1f', summ, lat), MA.net_latency_s(gname, summ, lat)
    tA, tB = MA.scene_times('A'), MA.scene_times('B')
    te = emp['full']['time_ms_per_map'] / 1000.0
    r2, r3 = summ['L2']['ours_x1f'], summ['L3']['ours_x1f']
    sd = lambda r: (r.get('mae_std') or [np.nan] * 4)[k]
    pts = [('emp', TERMS['emp'], te, te, emp['full']['mae'][k], np.nan, 'emp'),
           ('geo', TERMS['geo'].format(net=gnet), t_geo, t_geo, g['mae'][k], np.nan, 'net'),
           ('old2', TERMS['old2'], tA['old2'], tB['old2'], summ['L3']['identity']['mae'][k], np.nan, 'sim'),
           ('old2_ref', TERMS['old2_ref'], tA['old2'] + t_ref, tB['old2'] + t_ref, r3['mae'][k], sd(r3), 'ref'),
           ('t2', TERMS['t2'], tA['t2'], tB['t2'], summ['L2']['identity']['mae'][k], np.nan, 'sim'),
           ('t2_ref', TERMS['t2_ref'], tA['t2'] + t_ref, tB['t2'] + t_ref, r2['mae'][k], sd(r2), 'ref'),
           ('t4', TERMS['t4'], tA['t4'], tB['t4'], 0.0, np.nan, 'ref4')]
    sty = {'emp': dict(marker='^', mfc='white', mec=OK['green']), 'net': dict(marker='s', mfc='white', mec=OK['grey']),
           'sim': dict(marker='o', mfc='white', mec=OK['blue']), 'ref': dict(marker='o', mfc=R_COL, mec=R_COL),
           'ref4': dict(marker='*', mfc='black', mec='black')}
    fig, ax = plt.subplots(figsize=(90 * MM, 72 * MM))
    xy, segs = {}, []
    rep.append(f'\n[{name}] 纵轴 {ylab}; 横向区间 = 中等场景到复杂场景, 点在两者的几何平均处')
    for key, lab, a_, b_, y, e, kind in pts:
        xm = float(np.sqrt(a_ * b_))
        xy[key] = (xm, y)
        if b_ > a_ * 1.01:
            ax.plot([a_, b_], [y, y], color=sty[kind]['mec'], lw=0.9, solid_capstyle='butt', zorder=2)
            ax.plot([a_, b_], [y, y], ls='none', marker='|', ms=4, mew=0.8, color=sty[kind]['mec'], zorder=2)
            segs.append(((a_, y), (b_, y)))
        ax.errorbar(xm, y, yerr=None if e != e else e, ls='none', ms=4.5 if kind != 'ref4' else 7.5, capsize=1.5,
                    elinewidth=0.6, mew=0.8, color=sty[kind]['mec'], zorder=3, **sty[kind])
        if e == e:
            segs.append(((xm, y - e), (xm, y + e)))
        rep.append(f'   {lab:<34} 中等 {a_:9.3f} s  复杂 {b_:9.3f} s  MAE {y:6.3f} dB  '
                   f'相对 IRT4HR 便宜 {tA["t4"] / a_:6.1f}x / {tB["t4"] / b_:6.1f}x')
    for k1, k2 in (('old2', 'old2_ref'), ('t2', 't2_ref')):
        ax.annotate('', xy=xy[k2], xytext=xy[k1],
                    arrowprops=dict(arrowstyle='->', color=R_COL, lw=0.8, shrinkA=3.5, shrinkB=3.5), zorder=1)
        segs.append((xy[k1], xy[k2]))
    ax.set_xscale('log')
    ax.set_xlim(3e-3, 5e2)
    ymax = max(p[4] for p in pts)
    ax.set_ylim(-0.06 * ymax, ymax * 1.12)
    ax.set_xlabel(TERMS['x_cost'])
    ax.set_ylabel(ylab)
    fig.tight_layout()

    # ---- 标签避让: 依次放置, 每个标签取第一个不压点、不压线、不压已放标签、不出框的位置
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(rnd)
    px = fig.dpi / 72.0
    mrk = []
    for key, lab, a_, b_, y, e, kind in pts:
        c = ax.transData.transform(xy[key])
        r = (7.5 if kind == 'ref4' else 4.5) / 2 * px + 1.0
        mrk.append(Bbox.from_extents(c[0] - r, c[1] - r, c[0] + r, c[1] + r))
    line_pts = np.vstack([_dense(ax.transData.transform(np.array(sg))) for sg in segs]) if segs else np.zeros((0, 2))
    placed = []
    for key, lab, a_, b_, y, e, kind in pts:
        cands = PREF.get(key, []) + [c for c in GENERIC if c not in PREF.get(key, [])]
        variants = [lab] + [lab.replace(sep, '\n' + sep.lstrip(), 1) for sep in (' (', ' + ') if sep in lab]
        chosen, best = None, None
        for ci, (dx, dy, ha, va) in enumerate(cands):
            for txt in variants:
                ann = ax.annotate(txt, xy[key], textcoords='offset points', xytext=(dx, dy), ha=ha, va=va,
                                  fontsize=5.8, multialignment=ha if ha != 'center' else 'center', zorder=4)
                bb = ann.get_window_extent(rnd)
                score = int(_hits(bb, mrk + placed, line_pts)) + int(not _inside(bb, axbb))
                ann.remove()
                if score == 0:
                    chosen = (txt, dx, dy, ha, va)
                    break
                if best is None or score < best[0]:
                    best = (score, (txt, dx, dy, ha, va))
            if chosen:
                break
        txt, dx, dy, ha, va = chosen or best[1]
        ann = ax.annotate(txt, xy[key], textcoords='offset points', xytext=(dx, dy), ha=ha, va=va,
                          fontsize=5.8, multialignment=ha if ha != 'center' else 'center', zorder=4)
        placed.append(ann.get_window_extent(rnd))
        rep.append(f'   标签 {lab:<34} 偏移 ({dx:+d}, {dy:+d}) pt, {ha}/{va}'
                   + (', 分两行' if '\n' in txt else '')
                   + ('' if chosen else '   !! 找不到完全不重叠的位置, 取了重叠最少的, 请看图'))
    save(plt, fig, out_dir, name, rep)

    # ---- 核对
    exp = EXPECT_F5[k]
    rep.append(f'   只用几何的点取该指标下最好的: {gnet}')
    chk_text(rep, '只用几何的点取的网络', gnet, EXPECT_GEO[k])
    for key, lab, a_, b_, y, e, kind in pts:
        if key in exp:
            tol = 0.0051 if key == 'emp' else 0.0011
            chk(rep, f'{lab} 的 MAE (dB)', float(y), exp[key], tol, '{:.3f}')
    if k == 3:
        for key, (ea, eb) in EXPECT_SPEED.items():
            p = [q for q in pts if q[0] == key][0]
            sa, sb = tA['t4'] / p[2], tB['t4'] / p[3]
            ga = f'{sa:.1f}' if ea.count('.') else f'{sa:.0f}'
            chk_text(rep, f'{p[1]} 中等场景加速比', ga, ea)
            chk_text(rep, f'{p[1]} 复杂场景加速比', f'{sb:.0f}', eb)
    NUM[name] = {q[0]: dict(label=q[1], cost_medium_s=q[2], cost_complex_s=q[3], mae=q[4], std=q[5]) for q in pts}


# ============================================================================ 图 6: 标签效率
def legend_clear(fig, ax, leg, texts):
    """图例框 (略放大) 里没有曲线、点和文字标注"""
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    bb = leg.get_window_extent(rnd)
    pts = []
    for ln in ax.get_lines():
        xy = np.asarray(ln.get_xydata(), float)
        xy = xy[np.isfinite(xy).all(1)]
        if len(xy) == 0:
            continue
        d = ln.get_transform().transform(xy)
        pts.append(_dense(d) if len(d) > 1 else d)
    pts = np.vstack(pts) if pts else np.zeros((0, 2))
    rects = [t.get_window_extent(rnd) for t in texts]
    return not _hits(bb, rects, pts, pad=2.0) and _inside(bb, ax.get_window_extent(rnd))


def stage_fig6(plt, out_dir, rep, summ):
    mae_id = summ['L2']['identity']['mae'][3]
    mae_full = summ['L2']['ours_x1f']['mae'][3]
    rows = []
    for cfg, div in FRAC_CFGS:
        g = summ['L2'].get(cfg)
        if not g:
            rep.append(f'   !! final_eval2_summary.json 里没有 {cfg}, 跳过这一点')
            continue
        mae = g['mae'][3]
        rows.append(dict(cfg=cfg, div=div, mae=mae, keep=(mae_id - mae) / (mae_id - mae_full) * 100))
    rows.sort(key=lambda r: -r['div'])
    fig, ax = plt.subplots(figsize=(88 * MM, 56 * MM))
    x = np.array([1.0 / r['div'] for r in rows])
    ax.plot(x, [r['mae'] for r in rows], 'o-', color=R_COL, ms=3.5, label=TERMS['f6_ref'], zorder=3)
    xl = (x.min() / 1.35, x.max() * 1.35)
    ax.plot(xl, [mae_id, mae_id], color=OK['blue'], ls='--', lw=0.9, label=TERMS['f6_id'])
    ax.plot(xl, [mae_full, mae_full], color='0.5', ls=':', lw=0.9, label=TERMS['f6_full'])
    texts = []
    for r, xi in zip(rows, x):
        if r['div'] > 1:
            texts.append(ax.annotate(f'{r["keep"]:.0f}%', (xi, r['mae']), textcoords='offset points',
                                     xytext=(0, 5), ha='center', fontsize=6, color=R_COL))
    ax.set_xscale('log', base=2)
    ax.set_xlim(*xl)
    ax.set_xticks(x)
    ax.set_xticklabels(['1' if r['div'] == 1 else f'1/{r["div"]}' for r in rows])
    ax.minorticks_off()
    ax.set_xlabel(TERMS['f6_x'])
    ax.set_ylabel(TERMS['y_all'])
    ax.set_ylim(0.35, mae_id * 1.08)
    fig.tight_layout()
    h, l = ax.get_legend_handles_labels()
    chosen = None
    for loc in ('center right', 'upper right', 'center', 'upper center', 'lower left', 'center left', 'lower right'):
        leg = ax.legend(h, l, loc=loc, fontsize=6, handlelength=2.4)
        if legend_clear(fig, ax, leg, texts):
            chosen = loc
            break
        leg.remove()
    if chosen is None:
        chosen = 'below axes (fallback)'
        ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=6)
    save(plt, fig, out_dir, 'Fig6_labels', rep)
    rep.append(f'\n[图 6] 标签效率 (阶数阶梯, 全部街道 MAE); 图例放在 {chosen}')
    rep.append(f'   IRT2HR {mae_id:.3f} dB, 完整训练 {mae_full:.3f} dB')
    for r in rows:
        lab = '1' if r['div'] == 1 else f"1/{r['div']}"
        rep.append(f"   训练图 {lab:<5} MAE {r['mae']:.3f} dB, 保留的精修收益 {r['keep']:.1f}%")
        if r['div'] in EXPECT_F6:
            em, ek = EXPECT_F6[r['div']]
            chk(rep, f'训练图 {lab} 的 MAE (dB)', r['mae'], em, 0.0011)
            if ek is not None:
                chk(rep, f'训练图 {lab} 保留的收益 (%)', r['keep'], ek, 0.51, '{:.1f}')
    rep.append('   图注相应改为: 图 6 标签效率。阶数阶梯上精修的 MAE 随训练图比例的变化, 标注的百分比为保留的'
               '精修收益。(图例已注明两条参照线, 图注不再重复)')
    NUM['fig6'] = dict(mae_id=mae_id, mae_full=mae_full, rows=rows, legend=chosen)


# ============================================================================ 本机 CPU
def stage_cpu(rep):
    rep.append('\n[CPU] 本机处理器 (4.4 节计时段用)')
    name = None
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
        name = str(winreg.QueryValueEx(k, 'ProcessorNameString')[0]).strip()
    except Exception as e:
        rep.append(f'   注册表读取失败 ({type(e).__name__}), 改用 platform: {platform.processor()}')
    rep.append(f'   CPU 全名: {name}')
    rep.append(f'   逻辑处理器数: {os.cpu_count()}   platform 标识: {platform.processor()}')
    gpu = None
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=15)
        gpu = r.stdout.strip() or None
    except Exception:
        pass
    rep.append(f'   GPU (nvidia-smi): {gpu}')
    lat_p = os.path.join(MA.OUT, 'latency.json')
    if os.path.exists(lat_p):
        lat = json.load(open(lat_p, encoding='utf-8'))
        same = str(lat.get('cpu', '')).strip() == str(platform.processor() or platform.machine()).strip()
        rep.append(f"   latency.json 记录的 CPU 标识: {lat.get('cpu')}  线程 {lat.get('cpu_threads')}  "
                   f"GPU {lat.get('gpu')}")
        rep.append('   -> ' + ('与本机一致: 网络在 CPU 上的推理时间和经验模型的耗时就是在这台机器上测的'
                                if same else '与本机不一致: 计时不是在这台机器上做的, 请告诉我'))
    NUM['cpu'] = dict(name=name, logical=os.cpu_count(), platform=platform.processor(), gpu=gpu)


# ============================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v4dir', default=None, help='新图 4 的输出文件夹 (默认取 paper_assets 下最新的 v4_*)')
    ap.add_argument('--sec2', default=None, help='sec2_train.json 的路径 (默认取最新的 sec2_train_*)')
    ap.add_argument('--stages', default='fig1,fig2,fig5,figS1,fig6,cpu')
    a = ap.parse_args()
    stages = [s.strip() for s in a.stages.split(',') if s.strip()]
    out_dir = os.path.join(MA.OUT, 'v5_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out_dir)
    rep = ['=' * 100, f"make_figs5 汇总  {time.strftime('%Y-%m-%d %H:%M')}   输出 {out_dir}", '=' * 100]
    P(rep[1])
    plt = MA.style()
    summ = lat = emp = None
    if any(s in stages for s in ('fig5', 'figS1', 'fig6')):
        summ = MA.load_summary()
        if summ is None:
            sys.exit('找不到 final_eval2_summary.json (应与本脚本在同一文件夹)')
    if any(s in stages for s in ('fig2', 'fig5', 'figS1')):
        lat = json.load(open(need(os.path.join(MA.OUT, 'latency.json')), encoding='utf-8'))
    if any(s in stages for s in ('fig5', 'figS1')):
        emp = json.load(open(need(os.path.join(MA.OUT, 'empirical.json')), encoding='utf-8'))
    failed = []
    for s in stages:
        t0 = time.time()
        P(f'\n[{s}]')
        try:
            if s == 'fig1':
                stage_fig1(plt, out_dir, rep, a)
            elif s == 'fig2':
                stage_fig2(plt, out_dir, rep, a, lat)
            elif s == 'fig5':
                stage_frontier(plt, out_dir, rep, summ, lat, emp, 3, 'Fig5_frontier')
            elif s == 'figS1':
                stage_frontier(plt, out_dir, rep, summ, lat, emp, 2, 'FigS1_frontier_o2')
            elif s == 'fig6':
                stage_fig6(plt, out_dir, rep, summ)
            elif s == 'cpu':
                stage_cpu(rep)
            else:
                P(f'!! 未知步骤 {s}, 跳过')
        except Exception:
            failed.append(s)
            rep.append(f'\n!! 步骤 {s} 失败:\n' + traceback.format_exc())
            P(f'!! 步骤 {s} 失败 (其余步骤照常):')
            traceback.print_exc()
        P(f'   [{s}] 用时 {time.time() - t0:.1f} s')
    rep.append('\n' + '-' * 100)
    rep.append(f"[核对] 共 {CHK['n']} 项, " + ('全部一致' if CHK['bad'] == 0 else
                                            f"{CHK['bad']} 项不一致, 请把整份报告发我"))
    if failed:
        rep.append(f'失败的步骤: {", ".join(failed)}')
    with open(os.path.join(out_dir, 'figs5_report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')

    def _default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(os.path.join(out_dir, 'figs5_numbers.json'), 'w', encoding='utf-8') as f:
        json.dump(NUM, f, indent=1, ensure_ascii=False, default=_default)
    P('\n'.join(rep))
    P(f'\n完成。输出在 {out_dir}')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
