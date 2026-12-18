# -*- coding: utf-8 -*-
r"""
make_assets.py  —— 投稿用图表与补充数字 (按 Physical Communication / Elsevier 图件要求)   版本 v1 (2026-11-30)
=========================================================================================
放到:  D:\paper2\code_working\mycode20261126\make_assets.py
依赖 (同目录, 都已存在): train_unified3.py  run_batch4.py  eval_final2.py  sec2_stats.py
       final_eval2_summary.json  final_eval\*.npz  runs\<运行名>\best.pth  E:\data\packed (只读)
运行 (PowerShell). 前三步用 GPU, 请在 GPU 空闲时跑 (否则推理时间测不准):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe make_assets.py                    全部步骤, 约 25 分钟
    D:\paper2\.venv\Scripts\python.exe make_assets.py --stages figs      只重画图 (不碰 GPU, 1 分钟)

步骤 (--stages 逗号分隔, 默认全部, 按下列顺序执行; 每步结果存成文件, 后面的步骤和重画图都读文件):
  latency    GPU 与 CPU 上统一重测 6 个网络的单图推理时间                         约 5 分钟
  cdf        测试集逐像素 |误差| 直方图 (9 个条目), 用于误差分布图与尾部数字        约 14 分钟
             (模型和测试集都是定稿的, 只是补算误差分布; 不选模型、不调参; 脚本会核对
              由直方图算出的 MAE 与 final_eval2 报告一致)
  qual       定性对比: 按事先定的规则选 2 个测试场景 (L2 零线误差的 90 与 50 分位)   约 1 分钟
  empirical  经验路损模型 (对数距离 + 遮挡层), 验证子集上拟合, 测试集上评估 (CPU)    约 3 分钟
  sec2       Δ 刻画: 复用 sec2_stats.py 的统计, 只为重画投稿版的图 (CPU)          约 1 分钟
  figs       全部投稿用图 + 汇总数字表 (CPU)                                     约 1 分钟

输出: paper_assets\ (新建文件夹; 不覆盖任何已有文件)
  图 (每张三种格式): .pdf 矢量 (字体嵌入, 投稿首选) / .eps 矢量 / .png 600 dpi (插 Word 正文用);
     含栅格热图的定性图另出 .tif (600 dpi, LZW 压缩)
     fig_frontier_all   成本-精度前沿, 纵轴全部街道 MAE (每个面板各取最强几何直推, 含经验模型点)
     fig_frontier_o2    同上, 纵轴多层遮挡 MAE
     fig_breakeven      累计计算量随数据集规模变化 (回本图)
     fig_error_ccdf     |误差| 超过 x 的街道像素比例 (L2/L3 × 全部/多层遮挡)
     fig_qual_L2 / fig_qual_L3   定性对比 (2 个场景 × 6 列)
     fig_sec2           Δ 刻画 (两条阶梯: 分层箱线图 + 四类像素占比)
     fig_permap         逐图配对差值 (补充材料用)
  数: assets_report.txt (发给我), latency.json, cdf.npz, qual_data.npz, empirical.json, sec2.json
图件规格: 宽度按单栏 90 mm / 全宽 190 mm 设计, 字号 7-8 pt, 线宽 >= 0.5 pt; 矢量图字体嵌入
  (pdf.fonttype = 42); 栅格 600 dpi; 配色对色弱友好 (Okabe-Ito 线色, viridis / magma 色图); 无透明度
  (EPS 不支持透明)。图件编号 (Figure_1 ...) 定稿时再按正文顺序改名。

改动记录:
  v1 2026-11-30  新建。
"""
import os, sys, json, time, argparse, traceback, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'paper_assets')
STEPS = 36000
FLOOR, DB = -147.0, 100.0
BIN, NBIN = 0.1, 500                         # |误差| 直方图: 0.1 dB 一格, 0-50 dB (最后一格收尾部)
STRATA = ('o=0', 'o=1', 'o>=2', 'all')
MM = 1.0 / 25.4
OKABE = {'black': '#000000', 'orange': '#E69F00', 'sky': '#56B4E9', 'green': '#009E73',
         'yellow': '#F0E442', 'blue': '#0072B2', 'verm': '#D55E00', 'purple': '#CC79A7', 'grey': '#7F7F7F'}

# 单图推理时间要重测的网络: (标签, 配置名, 检查点阶梯, 种子)
LAT_MODELS = [('ours refiner', 'ours_x1f', 'L2', 0), ('WNet (x1r)', 'wnet_x1r', 'L2', 0),
              ('PMNet (x1r)', 'pmnet_x1r', 'L2', 0), ('ours geometry-only', 'ours_x1f_np', 'L3', 0),
              ('PMNet geometry-only', 'pmnet_x1_np', 'L3', 0), ('WNet geometry-only', 'wnet_x1_np', 'L3', 0)]
# 误差直方图条目: (键, 配置名或 identity, 检查点阶梯, 种子, 数据阶梯)
CDF_ENTRIES = [('L2_identity', 'identity', None, 0, 'L2'), ('L2_ours', 'ours_x1f', 'L2', 0, 'L2'),
               ('L2_wnet', 'wnet_x1r', 'L2', 0, 'L2'), ('L2_pmnet', 'pmnet_x1r', 'L2', 0, 'L2'),
               ('geo_ours', 'ours_x1f_np', 'L3', 0, 'L3'), ('geo_pmnet', 'pmnet_x1_np', 'L3', 0, 'L3'),
               ('L3_identity', 'identity', None, 0, 'L3'), ('L3_ours', 'ours_x1f', 'L3', 0, 'L3'),
               ('L3_wnet', 'wnet_x1r', 'L3', 0, 'L3')]
# WinProp 实测 (补充指令 2 号, 秒表区间, 秒) 与每图预处理; 与 plot_frontier2.py 相同
WINPROP = {'A': dict(name='Moderate scene (18 buildings)', old2=[2.912, 2.904, 2.911], hr2=[3.983, 3.951],
                     hr4=[31.275, 35.480], pre100=2.8, pre10=5.8),
           'B': dict(name='Dense scene (46 buildings)', old2=[2.919, 2.902, 2.910], hr2=[6.490, 6.498],
                     hr4=[152.869, 155.718], pre100=3.7, pre10=9.1)}
AMORTIZE = 80
# 前沿图各点标注的位置 (相对点的偏移 points, 水平/垂直对齐)
LABPOS = {'Empirical model': (0, -7, 'center', 'top'), 'Geometry-only CNN': (0, 6, 'center', 'bottom'),
          'Old IRT2': (6, 0, 'left', 'center'), 'Old IRT2 + refiner': (-6, 0, 'right', 'center'),
          'IRT2HR': (6, 3, 'left', 'bottom'), 'IRT2HR + refiner': (-6, -2, 'right', 'center'),
          'IRT4HR (reference)': (6, 5, 'left', 'bottom')}


def P(*x, **kw):
    print(*x, flush=True)


def jdump(obj, name):
    with open(os.path.join(OUT, name), 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


def jload(name):
    p = os.path.join(OUT, name)
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def scene_times(sc):
    w = WINPROP[sc]
    return dict(old2=float(np.mean(w['old2'])) + w['pre100'] / AMORTIZE,
                t2=float(np.mean(w['hr2'])) + w['pre10'] / AMORTIZE,
                t4=float(np.mean(w['hr4'])) + w['pre10'] / AMORTIZE)


# ============================================================================ 模型
def import_T():
    try:
        import train_unified3 as T
    except ModuleNotFoundError as ex:
        if getattr(ex, 'name', '') == 'train_unified3':
            sys.exit('找不到 train_unified3.py: 请把它和本脚本放在同一个文件夹 ' + HERE)
        raise
    return T


def make_runner(T, CFG, cfg, ck, sd, a, dev):
    if cfg == 'identity':
        return T.SimpleRunner('identity')
    from run_batch4 import make_argv
    args = T.parse_args(make_argv(CFG[cfg], ck, STEPS, sd, a.packed, a.code_dir))
    rdir = os.path.join(HERE, 'runs', T.run_name(args))
    r = T.Runner(args.model, args.mode, args.res, dev, args.geo, args.prior)
    r.net.load_state_dict(T.tload(os.path.join(rdir, 'best.pth'), dev))
    r.eval()
    return r


def free(dev):
    import gc
    gc.collect()
    if dev == 'cuda':
        import torch
        torch.cuda.empty_cache()


# ============================================================================ 1. 推理时间
def stage_latency(T, CFG, a):
    import torch
    data = T.Packed(a.packed, 'L2')
    devs = (['cuda'] if torch.cuda.is_available() else []) + ['cpu']
    res = {'models': {}, 'cpu': platform.processor() or platform.machine(),
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           'cpu_threads': torch.get_num_threads(), 'time': time.strftime('%Y-%m-%d %H:%M')}
    for dev in devs:
        for label, cfg, ck, sd in LAT_MODELS:
            try:
                r = make_runner(T, CFG, cfg, ck, sd, a, dev)
                nw, nr = (10, 30) if dev == 'cuda' else (3, 10)
                ms = T.measure_latency(r, data, dev, n_warm=nw, n_run=nr)
                res['models'].setdefault(cfg, {'label': label})[dev] = ms
                P(f'   [{dev}] {label:<22} {ms:8.1f} ms/图')
                del r
            except Exception:
                P(f'!! 推理时间失败: {cfg} on {dev}')
                traceback.print_exc()
            free(dev)
    jdump(res, 'latency.json')


# ============================================================================ 2. 误差直方图
def stage_cdf(T, CFG, a):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out, datas = {}, {}
    for key, cfg, ck, sd, lad in CDF_ENTRIES:
        try:
            t0 = time.time()
            if lad not in datas:
                datas[lad] = T.Packed(a.packed, lad)
            data = datas[lad]
            r = make_runner(T, CFG, cfg, ck, sd, a, dev)
            H = np.zeros((4, NBIN), np.int64)
            idx, occ = data.test_idx, data.occ_test
            with torch.no_grad():
                for s in range(0, len(idx), 8):
                    e = min(s + 8, len(idx))
                    b = data.batch(idx[s:e], dev)
                    pred = r.predict(b).clamp(0, 1)[:, 0]
                    err = (pred - b['hi'][:, 0]).abs() * DB
                    eb = torch.clamp((err / BIN).long(), max=NBIN - 1)
                    st = b['street'][:, 0]
                    o = torch.from_numpy(np.array(occ[s:e])).to(dev)
                    for k in range(4):
                        m = st if k == 3 else (st & (o == k))
                        H[k] += torch.bincount(eb[m], minlength=NBIN).cpu().numpy()
            out[key] = H
            mae = (H[3] * (np.arange(NBIN) + 0.5) * BIN).sum() / max(H[3].sum(), 1)
            P(f'   {key:<12} 全局 MAE (直方图) {mae:.3f} dB   用时 {time.time() - t0:.0f} s')
            del r
        except Exception:
            P(f'!! 误差直方图失败: {key}')
            traceback.print_exc()
        free(dev)
    np.savez_compressed(os.path.join(OUT, 'cdf.npz'), **out)


# ============================================================================ 3. 定性对比
def qual_selection():
    """规则 (事先定): 按 L2 零线 (IRT2HR 本身) 的逐对全局 MAE 排序, 取 90 分位与 50 分位最近的测试对"""
    z = np.load(os.path.join(HERE, 'final_eval', 'identity@L2.npz'))
    mae = z['S'][:, 3] / np.maximum(z['C'][:, 3], 1) * DB
    picks = []
    for q in (0.9, 0.5):
        j = int(np.argmin(np.abs(mae - np.quantile(mae, q))))
        picks.append(dict(rule=f'L2 zero-line MAE at {int(q * 100)}th percentile', j=j,
                          pair=int(z['idx'][j]), map=int(z['maps'][j]), zero_mae=float(mae[j])))
    return picks


def stage_qual(T, CFG, a):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    picks = qual_selection()
    arrs = {}
    for lad in ('L2', 'L3'):
        data = T.Packed(a.packed, lad)
        r = make_runner(T, CFG, 'ours_x1f', lad, 0, a, dev)
        for i, pk in enumerate(picks):
            b = data.batch(np.array([pk['pair']]), dev)
            with torch.no_grad():
                pred = r.predict(b).clamp(0, 1)[0, 0].float().cpu().numpy()
            arrs[f'{lad}_{i}_lo'] = b['lo'][0, 0].cpu().numpy()
            arrs[f'{lad}_{i}_ref'] = pred
            arrs[f'{lad}_{i}_hi'] = b['hi'][0, 0].cpu().numpy()
            arrs[f'{lad}_{i}_bld'] = b['g'][0, 0].cpu().numpy()
            arrs[f'{lad}_{i}_tx'] = np.asarray(data.tx[pk['pair']], dtype=np.float32)
        del r
        free(dev)
    np.savez_compressed(os.path.join(OUT, 'qual_data.npz'), **arrs)
    jdump(picks, 'qual_selection.json')
    for pk in picks:
        P(f"   {pk['rule']}: 测试对 {pk['pair']} (图 {pk['map']}), 零线 MAE {pk['zero_mae']:.2f} dB")


# ============================================================================ 4. 经验模型
def stage_empirical(a):
    L = lambda f, mm=False: np.load(os.path.join(a.packed, f + '.npy'), mmap_mode='r' if mm else None)
    pairs, tx, bld = L('pairs'), L('tx'), L('bld')
    hr4 = L('gain_hr4', True)
    val_idx, test_idx, occ_val, occ_test = L('val_sub_idx'), L('test_idx'), L('occ_val'), L('occ_test', True)
    S = 256
    YY, XX = np.mgrid[0:S, 0:S].astype(np.float32)

    def feats(k, occ):
        d = np.sqrt((YY - float(tx[k, 0])) ** 2 + (XX - float(tx[k, 1])) ** 2)
        ld = np.log10(np.maximum(d, 1.0))
        return np.stack([np.ones_like(ld), ld, (occ == 1).astype(np.float32), (occ >= 2).astype(np.float32)], -1)

    def db(k):
        return np.asarray(hr4[k]).astype(np.float32) * (DB / 255.0) + FLOOR

    # 拟合 (验证子集; 只用高于地板的街道像素): 完整模型 4 参数, 纯对数距离 2 参数
    A4, b4 = np.zeros((4, 4)), np.zeros(4)
    for j, k in enumerate(val_idx):
        street = bld[pairs[k, 0]] == 0
        m = street & (np.asarray(hr4[k]) > 0)
        X, y = feats(k, np.asarray(occ_val[j]))[m].astype(np.float64), db(k)[m].astype(np.float64)
        A4 += X.T @ X
        b4 += X.T @ y
    beta4 = np.linalg.solve(A4, b4)
    beta2 = np.linalg.solve(A4[:2, :2], b4[:2])

    # 经验模型要用到每个像素的遮挡层 o(p); 推理时要现算, 所以把这一步的耗时也计入 (复用 pack_data.py 的实现)
    t_occ = 0.0
    try:
        from pack_data import occlusion_count_map
        ts = []
        for k in test_idx[:20]:
            t0 = time.perf_counter()
            occlusion_count_map(bld[pairs[k, 0]] > 0, float(tx[k, 0]), float(tx[k, 1]))
            ts.append(time.perf_counter() - t0)
        t_occ = float(np.median(ts))
        P(f'   遮挡层计算 {1000 * t_occ:.1f} ms/图 (计入经验模型耗时)')
    except Exception as ex:
        P(f'   (没能计时遮挡层计算: {ex}; 经验模型耗时不含这一步)')
    res = {'beta_full': beta4.tolist(), 'beta_logdist': beta2.tolist(), 'occ_ms_per_map': 1000 * t_occ,
           'formula': 'G_dB = b0 + b1*log10(d/1m) + b2*[o=1] + b3*[o>=2], clipped to [-147,-47] dB',
           'fit_on': f'validation subset, {len(val_idx)} pairs, street pixels above floor'}
    for name, beta in (('full', beta4), ('logdist', np.r_[beta2, 0.0, 0.0])):
        Ssum, Qsum, Csum = np.zeros(4), np.zeros(4), np.zeros(4)
        E10 = np.zeros(4)
        maps = np.zeros(len(test_idx), np.int64)
        per = np.zeros((len(test_idx), 2, 2))        # 逐对: (全局, 多层) x (|e| 和, 像素数)
        t_pred = []
        for j, k in enumerate(test_idx):
            occ = np.asarray(occ_test[j])
            street = bld[pairs[k, 0]] == 0
            t0 = time.perf_counter()
            pred = np.clip(feats(k, occ) @ beta, FLOOR, FLOOR + DB)
            t_pred.append(time.perf_counter() - t0)
            e = np.abs(pred - db(k))
            maps[j] = pairs[k, 0]
            for s_ in range(4):
                m = street if s_ == 3 else (street & (occ == s_))
                Ssum[s_] += e[m].sum(); Qsum[s_] += (e[m] ** 2).sum(); Csum[s_] += m.sum()
                E10[s_] += (e[m] > 10).sum()
            per[j, 0] = [e[street].sum(), street.sum()]
            m2 = street & (occ >= 2)
            per[j, 1] = [e[m2].sum(), m2.sum()]
        c = np.maximum(Csum, 1)
        res[name] = {'mae': (Ssum / c).tolist(), 'rmse': np.sqrt(Qsum / c).tolist(),
                     'gt10_%': (100 * E10 / c).tolist(),
                     'time_ms_per_map': 1000 * (float(np.median(t_pred)) + (t_occ if name == 'full' else 0.0))}
        if name == 'full':
            np.savez_compressed(os.path.join(OUT, 'empirical_permap.npz'), per=per, maps=maps)
        P(f"   经验模型 [{name}]  全局 MAE {res[name]['mae'][3]:.2f} dB  o>=2 {res[name]['mae'][2]:.2f} dB  "
          f"每图 {res[name]['time_ms_per_map']:.1f} ms (CPU)")
    jdump(res, 'empirical.json')


# ============================================================================ 5. Δ 刻画 (复用 sec2_stats)
def stage_sec2(a):
    import sec2_stats as S2
    L = lambda f, mm=False: np.load(os.path.join(a.packed, f + '.npy'), mmap_mode='r' if mm else None)
    pairs, tx, bld = L('pairs'), L('tx'), L('bld')
    test_idx, occ_test = L('test_idx'), L('occ_test', True)
    gains = {k: L('gain_' + k, True) for k in ('old2', 'hr2', 'hr4')}
    rng = np.random.default_rng(0)
    acc = {k: S2.Acc() for k in S2.LADDERS}
    for j in range(len(test_idx)):
        k = int(test_idx[j])
        street = bld[pairs[k, 0]] == 0
        occ = np.asarray(occ_test[j])
        hi = np.asarray(gains['hr4'][k])
        for name, (lo_k, _, _) in S2.LADDERS.items():
            acc[name].add(np.asarray(gains[lo_k][k]), hi, street, occ, float(tx[k, 0]), float(tx[k, 1]), rng, 500)
    out = {}
    for name in S2.LADDERS:
        A = acc[name]
        area = A.hist.sum(1)
        out[name] = {'strata': [S2.hist_stats(A.hist[o]) for o in range(3)], 'all': S2.hist_stats(A.hist.sum(0)),
                     'area_%': (100 * area / max(area.sum(), 1)).tolist(), 'cls0': A.cls0.tolist(),
                     'clsF': A.clsF.tolist(),
                     'spearman_occ': S2.spearman(np.concatenate(A.sa), np.concatenate(A.so)),
                     'spearman_grad': S2.spearman(np.concatenate(A.sa), np.concatenate(A.sg))}
        P(f"   {name}: 平均|Δ| {out[name]['all']['mabs']:.2f} dB, Spearman(|Δ|,o) {out[name]['spearman_occ']:.3f}")
    jdump(out, 'sec2.json')


# ============================================================================ 6. 图
def style():
    import logging
    import matplotlib
    matplotlib.use('Agg')
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
    matplotlib.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7,
        'ytick.labelsize': 7, 'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'lines.linewidth': 1.0,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'axes.grid': True, 'grid.color': '0.88', 'grid.linewidth': 0.4, 'legend.frameon': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600, 'figure.dpi': 120,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
    import matplotlib.pyplot as plt
    return plt


def save(plt, fig, name, raster=False):
    base = os.path.join(OUT, name)
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.eps')
    fig.savefig(base + '.png', dpi=600)
    if raster:
        fig.savefig(base + '.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    P(f'   已写入 {name}.pdf / .eps / .png' + (' / .tif' if raster else ''))


def load_summary():
    p = os.path.join(HERE, 'final_eval2_summary.json')
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding='utf-8'))['ladders']


def net_latency_s(cfg, summ, lat):
    if lat and cfg in lat.get('models', {}) and 'cuda' in lat['models'][cfg]:
        return lat['models'][cfg]['cuda'] / 1000.0
    for lad in ('L2', 'L3'):
        g = summ.get(lad, {}).get(cfg)
        if g and g.get('latency_ms'):
            return g['latency_ms'] / 1000.0
    return 0.01


def fig_frontier(plt, summ, lat, emp, k, name, lines):
    ylab = 'MAE, all street pixels (dB)' if k == 3 else 'MAE, multiply occluded street pixels (dB)'
    geo = [(c, g) for c, g in summ['L3'].items() if c.endswith('_np')]
    gname, g = min(geo, key=lambda cg: cg[1]['mae'][k])
    gnet = {'ours_x1f_np': 'ours', 'pmnet_x1_np': 'PMNet', 'wnet_x1_np': 'WNet'}.get(gname, gname)
    t_ref = net_latency_s('ours_x1f', summ, lat)
    t_geo = net_latency_s(gname, summ, lat)
    sty = {'emp': dict(marker='^', mfc='white', mec=OKABE['green']), 'net': dict(marker='s', mfc='white', mec=OKABE['grey']),
           'sim': dict(marker='o', mfc='white', mec=OKABE['blue']), 'ref': dict(marker='o', mfc=OKABE['verm'], mec=OKABE['verm']),
           'ref4': dict(marker='*', mfc='black', mec='black')}
    fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 72 * MM), sharey=True)
    lines.append(f"\n[{name}] 纵轴: {ylab}; 只用几何取 {gname}; 网络时间 GPU (refiner {1000*t_ref:.1f} ms, 几何直推 {1000*t_geo:.1f} ms)")
    for ax, sc in zip(axes, ('A', 'B')):
        t = scene_times(sc)
        pts = []
        if emp:
            pts.append(('emp', 'Empirical model', emp['full']['time_ms_per_map'] / 1000.0, emp['full']['mae'][k], np.nan))
        pts.append(('net', f'Geometry-only CNN ({gnet})', t_geo, g['mae'][k], np.nan))
        pts.append(('sim', 'Old IRT2', t['old2'], summ['L3']['identity']['mae'][k], np.nan))
        r3 = summ['L3']['ours_x1f']
        pts.append(('ref', 'Old IRT2 + refiner', t['old2'] + t_ref, r3['mae'][k], r3['mae_std'][k]))
        pts.append(('sim', 'IRT2HR', t['t2'], summ['L2']['identity']['mae'][k], np.nan))
        r2 = summ['L2']['ours_x1f']
        pts.append(('ref', 'IRT2HR + refiner', t['t2'] + t_ref, r2['mae'][k], r2['mae_std'][k]))
        pts.append(('ref4', 'IRT4HR (reference)', t['t4'], 0.0, np.nan))
        best, front = np.inf, []
        for p in sorted(pts, key=lambda p: p[2]):
            if p[3] < best - 1e-12:
                front.append(p)
                best = p[3]
        ax.step([p[2] for p in front], [p[3] for p in front], where='post', ls='--', color='0.55', lw=0.7, zorder=1)
        for kind, lab, x, y, e in pts:
            ax.errorbar(x, y, yerr=None if e != e else e, ls='none', ms=5 if kind != 'ref4' else 8,
                        capsize=2, elinewidth=0.6, mew=0.8, color=sty[kind]['mec'], zorder=3, **sty[kind])
            key = 'Geometry-only CNN' if lab.startswith('Geometry-only') else lab
            dx, dy, ha, va = LABPOS.get(key, (5, 3, 'left', 'bottom'))
            ax.annotate(f'{lab}\n{y:.2f} dB', (x, y), textcoords='offset points', xytext=(dx, dy),
                        ha=ha, va=va, fontsize=5.8, linespacing=1.0)
            lines.append(f"   {sc}  {lab:<28} {x:9.3f} s  {y:6.3f} dB  加速比(相对 IRT4HR) {t['t4']/x:8.1f}"
                         f"  {'前沿' if any(q[1] == lab for q in front) else ''}")
        for (k1, k2) in (('Old IRT2', 'Old IRT2 + refiner'), ('IRT2HR', 'IRT2HR + refiner')):
            p1 = next(p for p in pts if p[1] == k1)
            p2 = next(p for p in pts if p[1] == k2)
            ax.annotate('', xy=(p2[2], p2[3]), xytext=(p1[2], p1[3]),
                        arrowprops=dict(arrowstyle='->', color=OKABE['verm'], lw=0.8, shrinkA=4, shrinkB=4), zorder=2)
        ax.set_xscale('log')
        ax.set_xlim(5e-4, 1e3)
        ax.set_xlabel('compute time per radio map (s)')
        ax.set_title(f"{WINPROP[sc]['name']}\nIRT2HR + refiner: {t['t4'] / (t['t2'] + t_ref):.0f}x cheaper than IRT4HR",
                     fontsize=7.5)
    axes[0].set_ylabel(ylab)
    ymax = max(p[3] for p in pts)
    axes[0].set_ylim(-0.04 * ymax, ymax * 1.18)
    fig.tight_layout()
    save(plt, fig, name)


def breakeven_rows(summ):
    """数据集规模 N (张无线电地图): 全部 IRT4HR 的计算量 = N t4;
       混合 = n 对训练标签 (t4 + t2) + 训练 GPU 时间 + 其余 N - n 张 (t2 + t_net), 训练对本身计入数据集。
       回本点 N* = n + (n t2 + T_train) / (t4 - t2 - t_net)。
       保守口径 (训练标签不计入数据集, 当作纯开销): 新图数 N_new* = (n (t4 + t2) + T_train) / (t4 - t2 - t_net)。"""
    rows = []
    T = import_T()
    from run_batch4 import CFG, make_argv
    for cfg, lab in (('ours_x1f', 'full'), ('ours_x1f_d8', '1/8'), ('ours_x1f_d16', '1/16')):
        g = summ['L2'].get(cfg)
        if not g:
            continue
        n, tmin = 44880, 70.0
        try:
            args = T.parse_args(make_argv(CFG[cfg], 'L2', STEPS, 0, r'E:\data\packed', T.CODE_DIR))
            s = json.load(open(os.path.join(HERE, 'runs', T.run_name(args), 'summary.json'), encoding='utf-8'))
            n, tmin = int(s.get('n_train_pairs', n)), float(s.get('train_min', tmin))
        except Exception:
            pass
        rows.append(dict(cfg=cfg, label=lab, n=n, T_train_s=60.0 * tmin, mae=g['mae'][3], mae_o2=g['mae'][2]))
    return rows


def fig_breakeven(plt, summ, lat, lines):
    rows = breakeven_rows(summ)
    t_net = net_latency_s('ours_x1f', summ, lat)
    cols = {'full': OKABE['verm'], '1/8': OKABE['orange'], '1/16': OKABE['purple']}
    fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 70 * MM), sharey=False)
    N = np.logspace(2, 6, 400)
    lines.append('\n[fig_breakeven] 回本点 (训练对计入数据集; 括号内为保守口径: 训练标签当纯开销时需再精修的新图数)')
    for ax, sc in zip(axes, ('A', 'B')):
        t = scene_times(sc)
        ax.loglog(N, N * t['t4'] / 3600, color='black', lw=1.1, label='all IRT4HR (0 dB, reference)')
        ax.loglog(N, N * t['t2'] / 3600, color=OKABE['blue'], lw=0.9, ls='--',
                  label=f"all IRT2HR ({summ['L2']['identity']['mae'][3]:.2f} dB)")
        for r in rows:
            n, Tt = r['n'], r['T_train_s']
            NN = N[N >= n]
            cost = (n * (t['t4'] + t['t2']) + Tt + (NN - n) * (t['t2'] + t_net)) / 3600
            ax.loglog(NN, cost, color=cols[r['label']], lw=1.0,
                      label=f"hybrid, {r['label']} labels ({r['mae']:.2f} dB)")
            nstar = n + (n * t['t2'] + Tt) / (t['t4'] - t['t2'] - t_net)
            nnew = (n * (t['t4'] + t['t2']) + Tt) / (t['t4'] - t['t2'] - t_net)
            ax.plot([nstar], [nstar * t['t4'] / 3600], 'o', ms=3.5, color=cols[r['label']], mfc='white', mew=0.8)
            ax.annotate(f'{nstar / 1000:.1f}k', (nstar, nstar * t['t4'] / 3600), textcoords='offset points',
                        xytext=(-4, 4), ha='right', va='bottom', fontsize=6, color=cols[r['label']])
            lines.append(f"   {sc}  {r['label']:<5} n={n:6d}  MAE {r['mae']:.3f} dB  N* = {nstar:8.0f}  ({nnew:8.0f})")
        ax.set_xlabel('dataset size N (radio maps)')
        ax.set_title(WINPROP[sc]['name'])
        ax.set_xlim(1e2, 1e6)
    axes[0].set_ylabel('total compute (h)')
    axes[1].legend(loc='upper left', fontsize=6)
    fig.tight_layout()
    save(plt, fig, 'fig_breakeven')


def fig_ccdf(plt, cdf, summ, lines):
    x = (np.arange(NBIN) + 1) * BIN
    show = [('identity', 'cheap simulation', OKABE['blue'], '--'), ('geo', 'geometry-only CNN', OKABE['grey'], ':'),
            ('wnet', 'WNet (x1r)', OKABE['sky'], '-'), ('ours', 'ours (refiner)', OKABE['verm'], '-')]
    fig, axes = plt.subplots(2, 2, figsize=(140 * MM, 105 * MM), sharex=True)
    lines.append('\n[fig_error_ccdf] |误差| 超过 3 / 6 / 10 dB 的街道像素比例 % (全部; 多层遮挡), 及直方图 MAE 与报告的核对')
    for r_, lad in enumerate(('L2', 'L3')):
        for c_, (k, kn) in enumerate(((3, 'all street pixels'), (2, 'multiply occluded'))):
            ax = axes[r_, c_]
            for key, lab, col, ls in show:
                kk = 'geo_ours' if key == 'geo' else f'{lad}_{key}'
                if kk not in cdf:
                    continue
                H = cdf[kk][k].astype(np.float64)
                cc = 1.0 - np.cumsum(H) / max(H.sum(), 1)
                ax.semilogy(x, np.maximum(cc, 1e-6), color=col, ls=ls, lw=1.0, label=lab)
                tail = [100 * cc[int(round(v / BIN)) - 1] for v in (3, 6, 10)]
                mae_h = (H * (np.arange(NBIN) + 0.5) * BIN).sum() / max(H.sum(), 1)
                lines.append(f"   {lad} {kn:<18} {lab:<18} >3/6/10 dB: {tail[0]:6.2f} {tail[1]:6.2f} {tail[2]:6.2f}"
                             f"   直方图 MAE {mae_h:.3f}")
            ax.set_xlim(0, 20)
            ax.set_ylim(1e-4, 1.2)
            ax.set_title(f'{lad}: {kn}')
            if r_ == 1:
                ax.set_xlabel('absolute error x (dB)')
            if c_ == 0:
                ax.set_ylabel('fraction with |error| > x')
    axes[0, 0].legend(loc='upper right')
    fig.tight_layout()
    save(plt, fig, 'fig_error_ccdf')


def fig_qual(plt, qd, picks, lad, lines):
    from matplotlib import colors as mcolors
    gain_cm = plt.get_cmap('viridis').copy()
    gain_cm.set_bad('0.85')
    err_cm = plt.get_cmap('magma').copy()
    err_cm.set_bad('0.85')
    inp = 'IRT2HR (input)' if lad == 'L2' else 'old IRT2 (input)'
    titles = ['geometry and Tx', inp, 'IRT2HR + refiner' if lad == 'L2' else 'old IRT2 + refiner',
              'IRT4HR (target)', '|input − target|', '|refined − target|']
    nrow = len(picks)
    fig, axes = plt.subplots(nrow, 6, figsize=(190 * MM, (36 * nrow + 8) * MM))
    axes = np.atleast_2d(axes)
    for i in range(nrow):
        lo, ref, hi = qd[f'{lad}_{i}_lo'] * DB + FLOOR, qd[f'{lad}_{i}_ref'] * DB + FLOOR, qd[f'{lad}_{i}_hi'] * DB + FLOOR
        bld = qd[f'{lad}_{i}_bld'] > 0.5
        ty, tx = qd[f'{lad}_{i}_tx']
        mk = lambda v: np.ma.masked_where(bld, v)
        e_in, e_ref = np.abs(lo - hi), np.abs(ref - hi)
        st = ~bld
        mae_in, mae_ref = float(e_in[st].mean()), float(e_ref[st].mean())
        ims = [None] * 6
        axes[i, 0].imshow(np.where(bld, 0.0, 1.0), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axes[i, 0].plot([tx], [ty], marker='*', color=OKABE['verm'], ms=6, mec='black', mew=0.4)
        for c_, v in ((1, lo), (2, ref), (3, hi)):
            ims[c_] = axes[i, c_].imshow(mk(v), cmap=gain_cm, vmin=FLOOR, vmax=FLOOR + DB, interpolation='nearest')
        for c_, v in ((4, e_in), (5, e_ref)):
            ims[c_] = axes[i, c_].imshow(mk(v), cmap=err_cm, norm=mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=10),
                                         interpolation='nearest')
        axes[i, 4].set_xlabel(f'MAE {mae_in:.2f} dB', fontsize=6.5, labelpad=1)
        axes[i, 5].set_xlabel(f'MAE {mae_ref:.2f} dB', fontsize=6.5, labelpad=1)
        axes[i, 0].set_ylabel(f"scene {i + 1}\n({picks[i]['rule'].split(' at ')[1].replace('th percentile', 'th pct.')})",
                              fontsize=6.5)
        lines.append(f"   [{lad}] 场景 {i + 1}: {picks[i]['rule']}, 测试对 {picks[i]['pair']} (图 {picks[i]['map']}): "
                     f"输入 MAE {mae_in:.2f} dB -> 精修 {mae_ref:.2f} dB")
        for c_ in range(6):
            ax = axes[i, c_]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if i == 0:
                ax.set_title(titles[c_], fontsize=7)
    fig.subplots_adjust(left=0.05, right=0.90, wspace=0.04, hspace=0.12)
    cax1 = fig.add_axes([0.915, 0.53, 0.012, 0.36])
    cax2 = fig.add_axes([0.915, 0.10, 0.012, 0.36])
    cb1 = fig.colorbar(ims[3], cax=cax1); cb1.set_label('path gain (dB)', fontsize=6.5)
    cb2 = fig.colorbar(ims[5], cax=cax2, extend='max'); cb2.set_label('abs. error (dB, sqrt scale)', fontsize=6.5)
    cb2.set_ticks([0, 1, 2, 5, 10])
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=6, width=0.5, length=2)
        cb.outline.set_linewidth(0.5)
    save(plt, fig, f'fig_qual_{lad}', raster=True)


def fig_sec2(plt, s2, lines):
    labels = ['o = 0', 'o = 1', 'o ≥ 2']
    cls_col = [('A: neither', '0.85'), ('B: target only', OKABE['orange']), ('C: both', OKABE['sky']),
               ('D: input only', '0.45')]
    fig, axes = plt.subplots(2, 2, figsize=(140 * MM, 100 * MM), gridspec_kw={'width_ratios': [1.25, 1]})
    lines.append('\n[fig_sec2] Δ 刻画 (测试集 5600 对)')
    for r_, (lad, desc) in enumerate((('L2', 'IRT2HR → IRT4HR'), ('L3', 'old IRT2 → IRT4HR'))):
        d = s2[lad]
        ax = axes[r_, 0]
        stats = [{'whislo': s['p5'], 'q1': s['p25'], 'med': s['p50'], 'q3': s['p75'], 'whishi': s['p95'],
                  'mean': s['mean'], 'label': labels[o]} for o, s in enumerate(d['strata'])]
        ax.bxp(stats, showmeans=True, showfliers=False, widths=0.45,
               boxprops=dict(linewidth=0.7), whiskerprops=dict(linewidth=0.7), capprops=dict(linewidth=0.7),
               medianprops=dict(color=OKABE['verm'], linewidth=0.9),
               meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=3.5))
        ax.axhline(0, color='0.5', lw=0.6)
        ax.set_ylabel('fidelity gap Δ (dB)')
        ax.set_title(f'({chr(97 + 2 * r_)}) {lad}: {desc}')
        ax = axes[r_, 1]
        cls = np.asarray(d['cls0'], np.float64)
        frac = 100 * cls / np.maximum(cls.sum(1, keepdims=True), 1)
        bottom = np.zeros(3)
        for ci, (lab, col) in enumerate(cls_col):
            ax.bar(range(3), frac[:, ci], bottom=bottom, color=col, edgecolor='black', linewidth=0.4,
                   width=0.6, label=lab)
            bottom += frac[:, ci]
        ax.set_xticks(range(3)); ax.set_xticklabels(labels)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 100)
        ax.set_ylabel('share of street pixels (%)')
        ax.set_title(f'({chr(98 + 2 * r_)}) {lad}: pixel classes')
        bshare = 100 * cls[:, 1].sum() / max(cls.sum(), 1)
        lines.append(f"   {lad}: 面积 % {['%.1f' % v for v in d['area_%']]}, 平均Δ {[round(s['mean'], 2) for s in d['strata']]}, "
                     f"平均|Δ| {[round(s['mabs'], 2) for s in d['strata']]}, Δ<-1.25 dB % {round(d['all']['neg125'], 2)}, "
                     f"B 类 {bshare:.2f}% 街道, Spearman(|Δ|,o) {d['spearman_occ']:.3f} / (|Δ|,|∇M4|) {d['spearman_grad']:.3f}")
    axes[1, 1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6)
    fig.tight_layout()
    save(plt, fig, 'fig_sec2')


def fig_permap(plt, a, lines):
    T = import_T()
    import eval_final2 as E2
    from run_batch4 import CFG
    ents = E2.entries(T, CFG, a.packed, a.code_dir, os.path.join(HERE, 'runs'))
    res = {}
    for key, ent in ents.items():
        p = os.path.join(HERE, 'final_eval', key + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            res.setdefault((ent['ladder'], ent['cfg']), []).append({k: z[k] for k in z.files})

    def mv(lad, cfg, k=3):
        ms = res.get((lad, cfg))
        if not ms:
            return None, None
        vs = [E2.per_map(M, M['maps'], k)[1] for M in ms]
        return E2.per_map(ms[0], ms[0]['maps'], k)[0], np.mean(vs, 0)
    comps = [('L2', 'ours_x1f', 'identity', 'refiner − IRT2HR'), ('L2', 'ours_x1f', 'wnet_x1r', 'ours − WNet'),
             ('L2', 'ours_x1', 'ours_x1f', 'without R1'), ('L2', 'wnet_x1', 'wnet_x1r', 'without R2'),
             ('L2', 'ours_x1f_d8', 'ours_x1f', '1/8 labels'), ('L3', 'ours_x1f', 'identity', 'refiner − old IRT2 (L3)')]
    fig, ax = plt.subplots(figsize=(140 * MM, 62 * MM))
    rng = np.random.default_rng(0)
    lines.append('\n[fig_permap] 逐图差值 (前者 - 后者, dB; 负 = 前者更好)')
    labs = []
    for i, (lad, x, y, lab) in enumerate(comps):
        ux, vx = mv(lad, x)
        uy, vy = mv(lad, y)
        if vx is None or vy is None:
            continue
        d = vx - vy
        labs.append((i, lab))
        ax.scatter(i + rng.uniform(-0.18, 0.18, d.size), d, s=4, color=OKABE['blue'], linewidths=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color=OKABE['verm'], lw=1.2)
        lines.append(f"   {lab:<26} 中位 {np.median(d):+.3f}  均值 {d.mean():+.3f}  前者更好的图 {int((d < 0).sum())}/{d.size}")
        if x == 'ours_x1f' and y == 'identity' and lad == 'L2':
            worse = np.flatnonzero(d > 0)
            for w in worse:
                ms = res[('L2', 'identity')][0]
                sel = ms['maps'] == ux[w]
                share2 = ms['C'][sel, 2].sum() / max(ms['C'][sel, 3].sum(), 1)
                lines.append(f"      精修后变差的图 {int(ux[w])}: IRT2HR {vy[w]:.3f} -> 精修 {vx[w]:.3f} dB, "
                             f"多层遮挡占街道 {100 * share2:.1f}%")
    ax.axhline(0, color='0.4', lw=0.6)
    ax.set_xticks([i for i, _ in labs])
    ax.set_xticklabels([l for _, l in labs], rotation=20, ha='right')
    ax.set_ylabel('per-map MAE difference (dB)')
    ax.set_yscale('symlog', linthresh=0.1)
    fig.tight_layout()
    save(plt, fig, 'fig_permap')


def stage_figs(a):
    plt = style()
    lines = ['=' * 100, 'make_assets 汇总  ' + time.strftime('%Y-%m-%d %H:%M'), '=' * 100]
    summ = load_summary()
    lat, emp, s2 = jload('latency.json'), jload('empirical.json'), jload('sec2.json')
    if lat:
        lines.append(f"\n[推理时间] GPU {lat.get('gpu')}, CPU {lat.get('cpu')} ({lat.get('cpu_threads')} 线程), 测于 {lat.get('time')}")
        lines.append(f"   {'网络':<24}{'GPU ms':>10}{'CPU ms':>10}")
        for cfg, v in lat['models'].items():
            lines.append(f"   {v['label']:<24}{v.get('cuda', float('nan')):>10.1f}{v.get('cpu', float('nan')):>10.1f}")
    if emp:
        lines.append(f"\n[经验模型] {emp['formula']}; 拟合: {emp['fit_on']}")
        lines.append(f"   参数 (完整) {['%.2f' % v for v in emp['beta_full']]}; 纯对数距离 {['%.2f' % v for v in emp['beta_logdist']]}")
        for nm in ('full', 'logdist'):
            e = emp[nm]
            lines.append(f"   [{nm}] MAE o=0/1/>=2/全部 {['%.2f' % v for v in e['mae']]} dB; RMSE 全部 {e['rmse'][3]:.2f}; "
                         f">10 dB {e['gt10_%'][3]:.1f}%; 每图 {e['time_ms_per_map']:.1f} ms (CPU)")
    jobs = []
    if summ:
        jobs += [lambda: fig_frontier(plt, summ, lat, emp, 3, 'fig_frontier_all', lines),
                 lambda: fig_frontier(plt, summ, lat, emp, 2, 'fig_frontier_o2', lines),
                 lambda: fig_breakeven(plt, summ, lat, lines)]
    else:
        P('!! 没有 final_eval2_summary.json, 跳过前沿图与回本图')
    cdfp = os.path.join(OUT, 'cdf.npz')
    if os.path.exists(cdfp) and summ:
        cdf = dict(np.load(cdfp))
        jobs.append(lambda: fig_ccdf(plt, cdf, summ, lines))
    qp, sel = os.path.join(OUT, 'qual_data.npz'), jload('qual_selection.json')
    if os.path.exists(qp) and sel:
        qd = dict(np.load(qp))
        lines.append('\n[定性对比] 选图规则: 按 L2 零线逐对全局 MAE 取 90 与 50 分位最近的测试对 (事先定)')
        jobs += [lambda: fig_qual(plt, qd, sel, 'L2', lines), lambda: fig_qual(plt, qd, sel, 'L3', lines)]
    if s2:
        jobs.append(lambda: fig_sec2(plt, s2, lines))
    jobs.append(lambda: fig_permap(plt, a, lines))
    for job in jobs:
        try:
            job()
        except Exception:
            P('!! 某张图失败 (其余照常):')
            traceback.print_exc()
    with open(os.path.join(OUT, 'assets_report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    P('\n'.join(lines))
    P(f'\n已写入 {os.path.join(OUT, "assets_report.txt")}')


# ============================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='latency,cdf,qual,empirical,sec2,figs')
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--code_dir', default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    stages = [s.strip() for s in a.stages.split(',') if s.strip()]
    T = import_T()
    from run_batch4 import CFG
    if a.code_dir is None:
        a.code_dir = T.CODE_DIR
    add = getattr(T, 'add_code_dir', None)
    if add:
        add(a.code_dir)
    P('=' * 78)
    P('make_assets', time.strftime('%Y-%m-%d %H:%M'), '  步骤:', ', '.join(stages))
    if any(s in stages for s in ('latency', 'cdf', 'qual')):
        P('   提醒: latency / cdf / qual 要用 GPU; 测推理时间时请确认没有别的程序在用 GPU。')
    P('=' * 78, flush=True)
    for s in stages:
        t0 = time.time()
        P(f'\n[{s}]')
        try:
            if s == 'latency':
                stage_latency(T, CFG, a)
            elif s == 'cdf':
                stage_cdf(T, CFG, a)
            elif s == 'qual':
                stage_qual(T, CFG, a)
            elif s == 'empirical':
                stage_empirical(a)
            elif s == 'sec2':
                stage_sec2(a)
            elif s == 'figs':
                stage_figs(a)
            else:
                P(f'!! 未知步骤 {s}, 跳过')
        except Exception:
            P(f'!! 步骤 {s} 失败 (其余步骤照常继续):')
            traceback.print_exc()
        P(f'   [{s}] 用时 {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
