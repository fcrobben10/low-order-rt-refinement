# -*- coding: utf-8 -*-
r"""
make_figs4b.py —— make_figs4 的补丁: 重画图 3 (图例避开曲线) + 经验模型补进表 2 所缺的数   版本 v1 (2026-12-17)
=========================================================================================================
放到:  D:\paper2\code_working\mycode20261126\make_figs4b.py   (与 make_assets.py、make_figs4.py 同目录)
依赖 (都已存在, 只读, 不改任何旧文件):
       make_assets.py                      只借用它的绘图风格和常量, 不导入 torch
       paper_assets\cdf.npz                 测试集逐像素 |误差| 直方图 (种子 0), make_figs4 画图 3 用的就是它
       paper_assets\empirical.json          经验模型的系数与分层 MAE / RMSE
       paper_assets\latency.json            推理时间与计时平台 (只读出来写进报告)
       E:\data\packed                       测试集的建筑、发射机、IRT4HR 与遮挡深度 (只读)
运行 (PowerShell, 只用 CPU, 约 1-3 分钟, 不碰 GPU, GPU 在训练也可以跑):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe make_figs4b.py
可选:  --packed E:\data\packed   --stages fig3,emp

做两件事:
  fig3  重画正文图 3 (2 x 2, 全宽)。make_figs4 v1 的右上子图里, 图例压在旧 IRT2 那条虚线上。
        数据、曲线、配色、线型与 v1 完全相同, 只改图例位置: 对每一列, 按候选位置依次试放,
        检查图例框内有没有曲线经过, 取第一个不碰曲线的位置, 报告里写明取了哪个。
        报告里的 [核对] 行把 3 / 6 / 10 dB 处的尾部占比与 v1 报告逐个比对, 应全部"一致"。
  emp   经验模型补成表 2 一行时缺的"覆盖错判" (门限 -127 dB, 漏判 + 误报占街道像素 %),
        口径与 eval_final2.pair_metrics 逐行一致; 顺带复算分层 MAE / RMSE, 与 empirical.json
        比对 ([核对] 行应为"一致"), 并列出 latency.json 里记录的计时平台, 供 4.4 节计时段核对。

输出: paper_assets\v4b_<日期_时间>\   (新建文件夹, 不覆盖任何已有文件)
  Fig3_tails.pdf / .png     图 3 (pdf 矢量投稿用, png 600 dpi 插 Word 用)
  figs4b_report.txt         报告 (发给我)
  emp_cov.json              经验模型的数 (机器可读)

改动记录:
  v1 2026-12-17  新建。对应对话 7.92 末尾说的 "v1.1": 那一版留在 7.92 的沙箱里没能交出, 这里只重做
                 它要补的两件事, 不动 make_figs4.py 本身, 图 4 和图 S2 沿用 v4_20261216_221843 的输出。
"""
import os, sys, json, time, argparse, traceback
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
TAU_DB = -127.0                       # 覆盖门限, 与 eval_final2.TAUS_DB[0] 相同
LAD = {'L2': dict(name='order ladder', lo='IRT2HR', ref='IRT2HR + refinement'),
       'L3': dict(name='legacy ladder', lo='legacy IRT2', ref='legacy IRT2 + refinement')}
# 图例英文叫法 (与 make_figs4 v1 相同; 英文稿定名后只改这里)
TERMS = {'low': '{lo} (low tier)', 'geo': 'geometry-only predictor (ours)', 'ref': '{ref}'}
# make_figs4 v1 报告 (v4_20261216_221843) 里 |误差| 超过 3 / 6 / 10 dB 的街道像素 %, 用来核对数据没变
V1_TAILS = {('L2', 3): {'low': (7.841, 3.052, 1.275), 'geo': (14.416, 3.731, 0.871), 'ref': (2.264, 0.551, 0.110)},
            ('L2', 2): {'low': (19.498, 8.470, 3.721), 'geo': (30.968, 9.424, 2.373), 'ref': (6.251, 1.595, 0.332)},
            ('L3', 3): {'low': (33.191, 19.381, 13.823), 'geo': (14.416, 3.731, 0.871), 'ref': (7.743, 1.787, 0.371)},
            ('L3', 2): {'low': (69.932, 43.777, 32.324), 'geo': (30.968, 9.424, 2.373), 'ref': (17.560, 4.526, 0.973)}}
LEG_CANDIDATES = ('upper right', 'lower left', 'lower right', 'center right', 'upper center', 'center left')


def P(*x):
    print(*x, flush=True)


def need(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'缺文件: {path}')
    return path


# ============================================================================ 图 3
def curve(h):
    h = h.astype(np.float64)
    return 1.0 - np.cumsum(h) / max(h.sum(), 1.0)


def tail_at(cc, v):
    return 100.0 * cc[int(round(v / MA.BIN)) - 1]


def legend_hits_lines(fig, ax, leg):
    """图例框 (略放大) 里有没有本子图的曲线经过; 在显示坐标里把每段折线加密后判断"""
    fig.canvas.draw()
    bb = leg.get_window_extent(fig.canvas.get_renderer())
    pad = 2.0                                             # 像素, 留一点空隙
    x0, x1, y0, y1 = bb.x0 - pad, bb.x1 + pad, bb.y0 - pad, bb.y1 + pad
    t = np.linspace(0.0, 1.0, 9)
    for ln in ax.get_lines():
        xy = np.asarray(ln.get_xydata(), float)
        xy = xy[np.isfinite(xy).all(1)]
        if len(xy) < 2:
            continue
        pts = ax.transData.transform(xy)
        a, b = pts[:-1], pts[1:]
        dense = (a[:, None, :] * (1 - t)[None, :, None] + b[:, None, :] * t[None, :, None]).reshape(-1, 2)
        if ((dense[:, 0] >= x0) & (dense[:, 0] <= x1) & (dense[:, 1] >= y0) & (dense[:, 1] <= y1)).any():
            return True
    return False


def stage_fig3(plt, out_dir, rep):
    cdf = dict(np.load(need(os.path.join(MA.OUT, 'cdf.npz'))))
    for k in ('L2_identity', 'L2_ours', 'L3_identity', 'L3_ours', 'geo_ours'):
        need_key = k in cdf
        if not need_key:
            raise KeyError(f'cdf.npz 里没有条目 {k}')
    x = (np.arange(MA.NBIN) + 1) * MA.BIN
    fig, axes = plt.subplots(2, 2, figsize=(190 * MM, 104 * MM), sharex=True, sharey=True)
    rep.append('\n[图 3] |误差| 超过 3 / 6 / 10 dB 的街道像素 % (种子 0 的直方图), 与 make_figs4 v1 报告比对')
    n_bad = 0
    for c, lad in enumerate(('L2', 'L3')):
        L = LAD[lad]
        show = [('low', f'{lad}_identity', TERMS['low'].format(lo=L['lo']), OK['blue'], '--', 1.0),
                ('geo', 'geo_ours', TERMS['geo'], OK['grey'], ':', 1.0),
                ('ref', f'{lad}_ours', TERMS['ref'].format(ref=L['ref']), R_COL, '-', 1.2)]
        for r, (k, title) in enumerate(((3, 'all street pixels'), (2, 'multiply occluded street pixels'))):
            ax = axes[r, c]
            for tag, key, lab, col, ls, lw in show:
                cc = curve(cdf[key][k])
                ax.semilogy(x, np.maximum(cc, 1e-6), color=col, ls=ls, lw=lw, label=lab)
                t = [tail_at(cc, v) for v in (3, 6, 10)]
                ref = V1_TAILS[(lad, k)][tag]
                ok = all(abs(a - b) < 0.0015 + 1e-9 for a, b in zip(t, ref))
                n_bad += 0 if ok else 1
                rep.append(f"   [核对] {L['name']:<14} {title:<32} {lab:<32} "
                           f"{t[0]:7.3f} {t[1]:7.3f} {t[2]:7.3f}   v1 {ref[0]:7.3f} {ref[1]:7.3f} {ref[2]:7.3f}  "
                           f"{'一致' if ok else '不一致'}")
            ax.set_xlim(0, 20)
            ax.set_ylim(1e-4, 1.2)
            ax.set_title(f"{L['name']}: {title}", fontsize=7.5)
            if c == 0:
                ax.set_ylabel('fraction with |error| > x')
            if r == 1:
                ax.set_xlabel('absolute error x (dB)')
    fig.tight_layout(w_pad=1.2, h_pad=0.8)
    # 每列一个图例, 放在上行子图里, 位置自动避开曲线
    for c, lad in enumerate(('L2', 'L3')):
        ax = axes[0, c]
        h, l = ax.get_legend_handles_labels()
        chosen = None
        for loc in LEG_CANDIDATES:
            leg = ax.legend(h, l, loc=loc, fontsize=6.5, handlelength=2.4, borderaxespad=0.5)
            if not legend_hits_lines(fig, ax, leg):
                chosen = loc
                break
            leg.remove()
        if chosen is None:                                # 都碰线: 放到上行子图下方之外 (不会发生, 兜底)
            chosen = 'below axes (fallback)'
            ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=6.5)
        rep.append(f"   图例 ({LAD[lad]['name']} 列): 放在上行子图 {chosen}")
    rep.append(f"   -> 尾部占比与 v1 {'全部一致' if n_bad == 0 else f'有 {n_bad} 条不一致, 请把整份报告发我'}")
    base = os.path.join(out_dir, 'Fig3_tails')
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=600)
    plt.close(fig)
    rep.append('   已写入 Fig3_tails.pdf / .png')


# ============================================================================ 经验模型
def stage_emp(a, out_dir, rep):
    emp = json.load(open(need(os.path.join(MA.OUT, 'empirical.json')), encoding='utf-8'))
    beta = np.asarray(emp['beta_full'], np.float64)
    Lf = lambda f, mm=False: np.load(need(os.path.join(a.packed, f + '.npy')), mmap_mode='r' if mm else None)
    pairs, tx, bld = Lf('pairs'), Lf('tx'), Lf('bld')
    hr4, test_idx, occ_test = Lf('gain_hr4', True), Lf('test_idx'), Lf('occ_test', True)
    S = bld.shape[-1]
    YY, XX = np.mgrid[0:S, 0:S].astype(np.float32)
    thr = TAU_DB - 1e-4                    # eval_final2: 归一化门限 to_n(-127) - 1e-6, 即 -127 dB 再让 1e-4 dB
    Ssum, Qsum, Csum = np.zeros(4), np.zeros(4), np.zeros(4)
    n_st = n_T = n_P = n_miss = n_fa = 0
    maps = np.asarray(pairs[test_idx, 0])
    um = np.unique(maps)
    pm_S, pm_C = np.zeros(len(um)), np.zeros(len(um))
    pos = np.searchsorted(um, maps)
    t0 = time.time()
    for j, k in enumerate(np.asarray(test_idx)):
        k = int(k)
        occ = np.asarray(occ_test[j])
        street = np.asarray(bld[pairs[k, 0]]) == 0
        d = np.sqrt((YY - float(tx[k, 0])) ** 2 + (XX - float(tx[k, 1])) ** 2)
        ld = np.log10(np.maximum(d, 1.0))
        pred = beta[0] + beta[1] * ld + beta[2] * (occ == 1) + beta[3] * (occ >= 2)
        pred = np.clip(pred.astype(np.float32), FLOOR, FLOOR + DB)
        hi = np.asarray(hr4[k]).astype(np.float32) * (DB / 255.0) + FLOOR
        e = np.abs(pred.astype(np.float64) - hi.astype(np.float64))
        for s_ in range(4):
            m = street if s_ == 3 else (street & (occ == s_))
            Ssum[s_] += e[m].sum()
            Qsum[s_] += (e[m] ** 2).sum()
            Csum[s_] += m.sum()
        T = (hi >= thr) & street
        Pp = (pred >= thr) & street
        n_st += int(street.sum())
        n_T += int(T.sum())
        n_P += int(Pp.sum())
        n_miss += int((T & ~Pp).sum())
        n_fa += int((~T & Pp & street).sum())
        pm_S[pos[j]] += e[street].sum()
        pm_C[pos[j]] += street.sum()
        if (j + 1) % 1400 == 0:
            P(f'   经验模型: {j + 1}/{len(test_idx)} 对, 用时 {time.time() - t0:.0f} s')
    c = np.maximum(Csum, 1)
    mae, rmse = Ssum / c, np.sqrt(Qsum / c)
    st = max(n_st, 1)
    res = {'mae_o0_o1_o2_all': mae.tolist(), 'rmse_o0_o1_o2_all': rmse.tolist(),
           'truth_cov_%': 100 * n_T / st, 'pred_cov_%': 100 * n_P / st,
           'miss_%': 100 * n_miss / st, 'false_alarm_%': 100 * n_fa / st,
           'coverage_wrong_%': 100 * (n_miss + n_fa) / st, 'n_pairs': int(len(test_idx)), 'n_maps': int(len(um)),
           'per_map_mae_all': {'maps': um.tolist(), 'mae': (pm_S / np.maximum(pm_C, 1)).tolist()}}
    rep.append('\n[经验模型] 表 2 一行 (测试集全部街道像素汇总, 相对 IRT4HR)')
    rep.append(f"   MAE o=0 / o=1 / o>=2 / 全部   {mae[0]:.3f} / {mae[1]:.3f} / {mae[2]:.3f} / {mae[3]:.3f} dB")
    rep.append(f"   RMSE 全部 {rmse[3]:.3f} dB   (分层 {rmse[0]:.3f} / {rmse[1]:.3f} / {rmse[2]:.3f})")
    rep.append(f"   覆盖 (-127 dB): 真值有覆盖 {res['truth_cov_%']:.2f}%, 预测有覆盖 {res['pred_cov_%']:.2f}%; "
               f"漏判 {res['miss_%']:.2f}% + 误报 {res['false_alarm_%']:.2f}% = 覆盖错判 {res['coverage_wrong_%']:.2f}%"
               f"   <- 填进表 2")
    old_mae, old_rmse = emp['full']['mae'], emp['full']['rmse']
    ok = all(abs(u - v) < 0.002 for u, v in zip(mae, old_mae)) and all(abs(u - v) < 0.002 for u, v in zip(rmse, old_rmse))
    rep.append(f"   [核对] 与 empirical.json 比: MAE {[round(v, 3) for v in old_mae]}  "
               f"RMSE {[round(v, 3) for v in old_rmse]}  {'一致' if ok else '不一致 (请把整份报告发我)'}")
    rep.append(f"   每图耗时 (empirical.json) {emp['full'].get('time_ms_per_map', float('nan')):.1f} ms, "
               f"其中遮挡层计算 {emp.get('occ_ms_per_map', float('nan')):.1f} ms;  "
               f"|误差|>10 dB 占比 (全部) {emp['full'].get('gt10_%', [np.nan] * 4)[3]:.2f}%")
    with open(os.path.join(out_dir, 'emp_cov.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    # 计时平台 (latency.json 由 make_assets 的 latency 步骤写入; 经验模型的 empirical 步骤在同一台机器上跑)
    lat_p = os.path.join(MA.OUT, 'latency.json')
    rep.append('\n[计时平台] latency.json (网络的 GPU / CPU 推理时间在这台机器上测)')
    if os.path.exists(lat_p):
        lat = json.load(open(lat_p, encoding='utf-8'))
        rep.append(f"   CPU: {lat.get('cpu')}   torch 线程数: {lat.get('cpu_threads')}   GPU: {lat.get('gpu')}   "
                   f"测于 {lat.get('time')}")
        for cfg, v in lat.get('models', {}).items():
            rep.append(f"   {v.get('label', cfg):<22} GPU {v.get('cuda', float('nan')):7.1f} ms   "
                       f"CPU {v.get('cpu', float('nan')):7.1f} ms")
    else:
        rep.append('   (没有 latency.json)')
    rep.append('   请确认: WinProp 计时用的 i5-1135G7 是不是另一台机器。若是, 4.4 节写"网络和经验模型在训练网络的'
               '平台上计时", 并告诉我这台机器的 CPU 型号。')


# ============================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--stages', default='fig3,emp')
    a = ap.parse_args()
    stages = [s.strip() for s in a.stages.split(',') if s.strip()]
    out_dir = os.path.join(MA.OUT, 'v4b_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out_dir)
    rep = ['=' * 100, f"make_figs4b 汇总  {time.strftime('%Y-%m-%d %H:%M')}   输出 {out_dir}", '=' * 100]
    P(rep[1])
    plt = MA.style()
    failed = []
    for s in stages:
        t0 = time.time()
        P(f'\n[{s}]')
        try:
            if s == 'fig3':
                stage_fig3(plt, out_dir, rep)
            elif s == 'emp':
                stage_emp(a, out_dir, rep)
            else:
                P(f'!! 未知步骤 {s}, 跳过')
        except Exception:
            failed.append(s)
            rep.append(f'\n!! 步骤 {s} 失败:\n' + traceback.format_exc())
            P(f'!! 步骤 {s} 失败 (其余步骤照常):')
            traceback.print_exc()
        P(f'   [{s}] 用时 {time.time() - t0:.0f} s')
    with open(os.path.join(out_dir, 'figs4b_report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    P('\n'.join(rep))
    P(f'\n完成。输出在 {out_dir}')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
