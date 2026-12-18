# -*- coding: utf-8 -*-
r"""
winprop_package.py  —— 生成 WinProp 手动计时用的数据包 (只用 CPU, 约 1 分钟)
==========================================================================
放到:  D:\paper2\code_working\mycode20261126\winprop_package.py
运行 (PowerShell, 用 sionna_env —— 里面已有 opencv 和 matplotlib):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\sionna_env\Scripts\python.exe winprop_package.py
输出: D:\paper2\code_working\mycode20261126\winprop_pkg\  (脚本所在目录下; 不写 E:\data)
      —— 把整个文件夹拷到装 WinProp 的笔记本上, 按里面的 README_步骤.md 操作。

它做的事:
  1. 选图 (v2): 候选 = 测试集里 "四档数据都有" 的 140 个 (图, 发射机) 对。先按 "2 阶与 4 阶差别是否明显"
     过滤 (旧数据里 4 阶补出信号的面积、HighRes 里多层遮挡区的平均 Δ, 两者都不低于中位数),
     再按 "场景复杂度" (墙面数 = 多边形角点总数, IRT 的成本主要取决于它) 挑:
       A = 复杂度接近中位数 (代表性),  B = 复杂度接近 85% 分位 (偏复杂, 复核成本比例)。
     会打印候选统计, 并画 selection_check.png 直观展示两张图的 2 阶 / 4 阶差别。
  2. 把建筑底图矢量化 (与 03/04 号 Sionna 脚本同一做法: OpenCV 轮廓 + approxPolyDP, 拉高 25 m),
     多边形向外扩 0.5 m 补回像素边界, 写成:
        map_XXX.oda  —— WinProp 城市 ASCII 格式 (首选, WallMan 的 Convert Urban Database 可直接读)
        map_XXX.shp/.shx/.dbf —— ESRI Shapefile (备用; HEIGHT 字段 = 25)
  3. 发射机坐标 (米, 原点在地图左下角, y 向上, 高 1.5 m) 写进 README 和 tx_XXX.txt。
  4. 每张图一张 preview_XXX.png (底图 + 多边形轮廓 + 发射机), 用来在 WallMan 里核对朝向。
  5. 数据集里同一发射机的四档参考图拷到 reference\ (事后对照用, 笔记本上用不到)。
  6. README_步骤.md (逐步操作说明, 参数已填好) 和 timing_results.csv (计时表, 照填)。
"""
import os, csv, shutil, struct, argparse, datetime
import numpy as np
import cv2

H = W = 256
B_HEIGHT = 25.0
TX_H = 1.5
APPROX_EPS = 1.0


# ---------------------------------------------------------------- 几何
def signed_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _seg_intersect(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def is_simple(p):
    n = len(p)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _seg_intersect(a, b, p[j], p[(j + 1) % n]):
                return False
    return True


def offset_outward(p, d=0.5, limit=2.0):
    """CCW 多边形每个顶点沿角平分线外移 d (mitre), 尖角处限制在 limit*d 以内"""
    n = len(p)
    out = np.zeros_like(p)
    for i in range(n):
        prev, cur, nxt = p[i - 1], p[i], p[(i + 1) % n]
        e1, e2 = cur - prev, nxt - cur
        n1 = np.array([e1[1], -e1[0]]); n1 /= (np.linalg.norm(n1) + 1e-12)
        n2 = np.array([e2[1], -e2[0]]); n2 /= (np.linalg.norm(n2) + 1e-12)
        m = n1 + n2
        denom = 1.0 + float(np.dot(n1, n2))
        if denom < 1e-6:
            v = n1 * d
        else:
            v = m * d / denom
            L = np.linalg.norm(v)
            if L > limit * d:
                v = v / L * limit * d
        out[i] = cur + v
    return out


def building_polygons(binary):
    """返回 [N_i x 2 数组 (米, 原点左下, y 向上, CCW)], 以及多边形在像素坐标下的版本 (画图/核对用)"""
    cnts, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys, n_fallback = [], 0
    for c in cnts:
        if cv2.contourArea(c) < 2:
            continue
        cand = [cv2.approxPolyDP(c, APPROX_EPS, True).reshape(-1, 2).astype(float),
                c.reshape(-1, 2).astype(float),
                cv2.convexHull(c).reshape(-1, 2).astype(float)]
        chosen = None
        for k, ap in enumerate(cand):
            if len(ap) < 3:
                continue
            pts = np.stack([ap[:, 0] + 0.5, H - (ap[:, 1] + 0.5)], 1)      # 像素中心 -> 米
            if signed_area(pts) < 0:
                pts = pts[::-1]
            if abs(signed_area(pts)) < 0.5 or not is_simple(pts):
                continue
            big = offset_outward(pts)
            big[:, 0] = np.clip(big[:, 0], 0.01, W - 0.01)
            big[:, 1] = np.clip(big[:, 1], 0.01, H - 0.01)
            chosen = big if is_simple(big) else pts
            n_fallback += int(k > 0)
            break
        if chosen is not None:
            polys.append(chosen)
    return polys, n_fallback


def rasterize(polys):
    from matplotlib.path import Path
    yy, xx = np.mgrid[0:H, 0:W]
    pts = np.stack([xx.ravel() + 0.5, H - (yy.ravel() + 0.5)], 1)
    m = np.zeros(H * W, bool)
    for p in polys:
        m |= Path(p).contains_points(pts)
    return m.reshape(H, W)


# ---------------------------------------------------------------- 写文件
def write_oda(path, polys, map_id):
    with open(path, 'w', encoding='ascii', newline='\r\n') as f:
        f.write('* Urban Database\n')
        f.write(f'* RadioMapSeer map {map_id} (buildings_complete), vectorised for WinProp timing\n')
        f.write('* Coordinates in meters, origin = lower-left corner of the 256 m x 256 m map, y up\n')
        f.write('* All buildings 25 m high, one generic material (as in RadioMapSeer)\n')
        f.write('*\n')
        f.write(f'SETTINGS {len(polys)} 0 0 {W:.3f} {H:.3f} WallMan\n')
        f.write('BEGIN_MATERIAL\n')
        f.write('* [MATERIAL] [ID] [GENERAL] ["Name of Material"] [Thickness (in cm)] [Filled in Display] '
                '[Color: Red] [Color: Green] [Color: Blue]\n')
        f.write('* [MATERIAL] [ID] [FREQUENCY] [Frequency (in MHz)] [Dielectricity (relative)] '
                '[Permeability (relative)] [Conductivity (in S/m)] [Transmission Loss Vertical (in dB)] '
                '[Transmission Loss Horizontal (in dB)] [Reflection Loss (in dB)] [Diffraction Loss incident min '
                '(in dB)] [Diffraction Loss incident max (in dB)] [Diffraction Loss diffracted (in dB)]\n')
        f.write('MATERIAL 1 GENERAL "Generic" 30.00000 1 160 160 160\n')
        f.write('MATERIAL 1 FREQUENCY 5900.000 5.000000 1.000000 0.050000 20.000000 20.000000 '
                '9.000000 8.000000 15.000000 5.000000\n')
        f.write('END_MATERIAL\n')
        f.write('BEGIN_BUILDINGS\n')
        for i, p in enumerate(polys, 1):
            xy = ' '.join(f'{x:.3f} {y:.3f}' for x, y in p)
            f.write(f'{i} {len(p)} {xy} {B_HEIGHT:.3f} 1 0\n')       # 材料 1, 类型 0 = standard building
        f.write('END_BUILDINGS\n')


def write_shapefile(base, polys):
    """最小可用的 Polygon Shapefile (.shp/.shx/.dbf); 外环按 ESRI 约定为顺时针并闭合"""
    recs = []
    for p in polys:
        ring = p[::-1]                                   # CCW -> CW
        ring = np.vstack([ring, ring[:1]])               # 闭合
        xmin, ymin = ring.min(0); xmax, ymax = ring.max(0)
        content = struct.pack('<i4d2i', 5, xmin, ymin, xmax, ymax, 1, len(ring))
        content += struct.pack('<i', 0)
        content += b''.join(struct.pack('<2d', x, y) for x, y in ring)
        recs.append(content)
    allp = np.vstack(polys)
    bbox = (allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max())

    def header(length_words):
        return (struct.pack('>7i', 9994, 0, 0, 0, 0, 0, length_words) +
                struct.pack('<2i4d4d', 1000, 5, *bbox, 0.0, 0.0, 0.0, 0.0))
    shp_len = 50 + sum(4 + len(c) // 2 for c in recs)
    shx_len = 50 + 4 * len(recs)
    with open(base + '.shp', 'wb') as fs, open(base + '.shx', 'wb') as fx:
        fs.write(header(shp_len)); fx.write(header(shx_len))
        off = 50
        for i, c in enumerate(recs, 1):
            fs.write(struct.pack('>2i', i, len(c) // 2) + c)
            fx.write(struct.pack('>2i', off, len(c) // 2))
            off += 4 + len(c) // 2
    fields = [('ID', 'N', 10, 0), ('HEIGHT', 'N', 10, 2)]
    rec_len = 1 + sum(f[2] for f in fields)
    hdr_len = 32 + 32 * len(fields) + 1
    today = datetime.date.today()
    with open(base + '.dbf', 'wb') as fd:
        fd.write(struct.pack('<4BIHH20x', 3, today.year - 1900, today.month, today.day, len(polys), hdr_len, rec_len))
        for name, typ, ln, dec in fields:
            fd.write(struct.pack('<11sc4xBB14x', name.encode('ascii'), typ.encode('ascii'), ln, dec))
        fd.write(b'\r')
        for i in range(len(polys)):
            fd.write(b' ' + f'{i+1:>10d}'.encode() + f'{B_HEIGHT:>10.2f}'.encode())
        fd.write(b'\x1a')


def plot_selection(out, chosen, bld, g_old2, g_old4, g_hr2, g_hr4, old4_idx):
    """两张图各一行: 四档数据 + 两种 Δ, 直观看 2 阶 / 4 阶差别"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as ex:
        print('(选图核对图跳过:', ex, ')'); return
    pos4 = {int(k): j for j, k in enumerate(old4_idx)}
    fig, axes = plt.subplots(len(chosen), 6, figsize=(21, 3.9 * len(chosen)))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(chosen):
        k, m = c['k'], c['m']
        b = bld[m] > 0
        o2 = np.asarray(g_old2[k]) / 255.0; o4 = np.asarray(g_old4[pos4[k]]) / 255.0
        h2 = np.asarray(g_hr2[k]) / 255.0; h4 = np.asarray(g_hr4[k]) / 255.0
        panels = [(o2, 'old IRT2 (100 m tile)', 'viridis', 0, 1), (o4, 'old IRT4 (100 m tile)', 'viridis', 0, 1),
                  (h2, 'IRT2HighRes (10 m)', 'viridis', 0, 1), (h4, 'IRT4HighRes (10 m)', 'viridis', 0, 1),
                  (np.ma.masked_where(b, (o4 - o2) * 100), 'old IRT4 - old IRT2  (+-25 dB)', 'RdBu_r', -25, 25),
                  (np.ma.masked_where(b, (h4 - h2) * 100), 'IRT4HR - IRT2HR  (+-10 dB)', 'RdBu_r', -10, 10)]
        for col, (img, ttl, cm, lo, hi) in enumerate(panels):
            cmap = plt.get_cmap(cm).copy(); cmap.set_bad('0.7')
            ax = axes[r, col]
            ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(ttl, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{'AB'[r]}: map {m} tx {c['t']}\nwalls {c['walls']}, filled {c['B_old']*100:.1f}%", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'selection_check.png'), dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--rms', default=r'D:\paper1\RadioMapSeer')
    ap.add_argument('--hr2', default=r'E:\data\IRT2HighRes')
    ap.add_argument('--hr4', default=r'E:\data\IRT4HighRes')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'winprop_pkg'))
    ap.add_argument('--pairs', default='', help='手动指定两个 (图:发射机), 例如 650:3,672:41')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ref_dir = os.path.join(a.out, 'reference'); os.makedirs(ref_dir, exist_ok=True)

    L = lambda f, mm=False: np.load(os.path.join(a.packed, f + '.npy'), mmap_mode='r' if mm else None)
    pairs, split, tx, bld, old4_idx = L('pairs'), L('split'), L('tx'), L('bld'), L('old4_idx')
    g_old2, g_hr2, g_hr4, g_old4 = L('gain_old2', True), L('gain_hr2', True), L('gain_hr4', True), L('old4', True)
    test_idx, occ_test = L('test_idx'), L('occ_test', True)
    test_maps = sorted(set(int(m) for m in pairs[split == 2, 0]))
    # 复杂度: 每张测试图的墙面数 (多边形角点总数)
    walls = {m: int(sum(len(p) for p in building_polygons(bld[m].astype(np.uint8))[0])) for m in test_maps}
    # 每个 "四档都有" 的测试对: 2 阶 / 4 阶差别指标
    LV = 100.0 / 255.0
    cand = []
    for j, k in enumerate(old4_idx):
        k = int(k); m, t = int(pairs[k, 0]), int(pairs[k, 1])
        if m not in walls:
            continue
        pos = int(np.searchsorted(test_idx, k))
        if pos >= len(test_idx) or int(test_idx[pos]) != k:
            continue
        street = bld[m] == 0
        occ = np.asarray(occ_test[pos])
        o2 = np.asarray(g_old2[k]).astype(np.int16); o4 = np.asarray(g_old4[j]).astype(np.int16)
        h2 = np.asarray(g_hr2[k]).astype(np.int16); h4 = np.asarray(g_hr4[k]).astype(np.int16)
        ns = max(int(street.sum()), 1)
        deep = street & (occ == 2)
        cand.append({'m': m, 't': t, 'k': k, 'walls': walls[m], 'frac': float(bld[m].mean()),
                     'o2_share': float(deep.sum() / ns),
                     'B_old': float(((o2 == 0) & (o4 > 0) & street).sum() / ns),       # 旧数据: 4 阶补出信号的面积
                     'B_L3': float(((o2 == 0) & (h4 > 0) & street).sum() / ns),
                     'dHR_o2': float(((h4 - h2)[deep]).mean() * LV) if deep.any() else 0.0,   # HighRes: 多层遮挡区平均 Δ
                     'dOld_occ': float(((o4 - o2)[street & (occ > 0)]).mean() * LV) if (street & (occ > 0)).any() else 0.0})
    if a.pairs:
        want = [tuple(int(v) for v in s.split(':')) for s in a.pairs.split(',')]
        chosen = [next(c for c in cand if (c['m'], c['t']) == w) for w in want]
    else:
        med_B = np.median([c['B_old'] for c in cand]); med_d = np.median([c['dHR_o2'] for c in cand])
        ok = [c for c in cand if c['B_old'] >= med_B and c['dHR_o2'] >= med_d]
        if len(ok) < 2:
            ok = sorted(cand, key=lambda c: -(c['B_old'] / (med_B + 1e-9) + c['dHR_o2'] / (med_d + 1e-9)))[:20]
        wv = np.array(list(walls.values()))
        qA, qB = np.percentile(wv, 50), np.percentile(wv, 85)
        cA = min(ok, key=lambda c: (abs(c['walls'] - qA), -c['B_old']))
        cB = min([c for c in ok if c['m'] != cA['m']], key=lambda c: (abs(c['walls'] - qB), -c['B_old']))
        chosen = [cA, cB]
        print(f'候选 {len(cand)} 个测试对; 墙面数 中位数 {qA:.0f} / 85% 分位 {qB:.0f}; '
              f'"4 阶补出信号面积" 中位数 {med_B*100:.1f}%, "HighRes 多层遮挡区平均 Δ" 中位数 {med_d:.2f} dB; '
              f'两项都不低于中位数的 {len(ok)} 个')
    allB = np.array([c['B_old'] for c in cand]); alld = np.array([c['dHR_o2'] for c in cand])
    allw = np.array([c['walls'] for c in cand])
    for c in chosen:
        c['pct_B'] = float((allB <= c['B_old']).mean() * 100); c['pct_d'] = float((alld <= c['dHR_o2']).mean() * 100)
        c['pct_w'] = float((allw <= c['walls']).mean() * 100)
    plot_selection(a.out, chosen, bld, g_old2, g_old4, g_hr2, g_hr4, old4_idx)
    labels = ['A', 'B']
    info = []
    for lab, c in zip(labels, chosen):
        m, t, k = c['m'], c['t'], c['k']
        row, col = int(tx[k, 0]), int(tx[k, 1])
        binary = bld[m].astype(np.uint8)
        polys, nfb = building_polygons(binary)
        ras = rasterize(polys)
        iou = float((ras & (binary > 0)).sum() / max((ras | (binary > 0)).sum(), 1))
        base = os.path.join(a.out, f'map_{m}')
        write_oda(base + '.oda', polys, m)
        write_shapefile(base, polys)
        x_m, y_m = col + 0.5, H - (row + 0.5)
        with open(os.path.join(a.out, f'tx_{m}.txt'), 'w', encoding='utf-8') as f:
            f.write(f'map {m}  tx {t}\nx = {x_m:.2f} m\ny = {y_m:.2f} m\nz = {TX_H:.2f} m (above ground)\n'
                    f'power = 23 dBm, isotropic antenna, 5900 MHz\n')
        # 参考图
        srcs = {f'{m}_{t}_old_IRT2.png': os.path.join(a.rms, 'gain', 'IRT2', f'{m}_{t}.png'),
                f'{m}_{t}_old_IRT4.png': os.path.join(a.rms, 'gain', 'IRT4', f'{m}_{t}.png'),
                f'{m}_{t}_IRT2HighRes.png': os.path.join(a.hr2, f'{m}_{t}.png'),
                f'{m}_{t}_IRT4HighRes.png': os.path.join(a.hr4, f'{m}_{t}.png'),
                f'{m}_buildings.png': os.path.join(a.rms, 'png', 'buildings_complete', f'{m}.png'),
                f'{m}_{t}_antenna.png': os.path.join(a.rms, 'png', 'antennas', f'{m}_{t}.png')}
        for dst, src in srcs.items():
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(ref_dir, dst))
            else:
                for dp, _, fns in os.walk(os.path.dirname(src) if 'HighRes' not in src else
                                          (a.hr2 if 'IRT2HighRes' in dst else a.hr4)):
                    if os.path.basename(src) in fns:
                        shutil.copy2(os.path.join(dp, os.path.basename(src)), os.path.join(ref_dir, dst)); break
        # 预览
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 6.8))
            ax[0].imshow(binary, cmap='gray_r', extent=[0, W, 0, H])
            for p in polys:
                q = np.vstack([p, p[:1]])
                ax[0].plot(q[:, 0], q[:, 1], 'r-', lw=0.6)
            ax[0].plot([x_m], [y_m], 'b*', ms=14)
            ax[0].set_title(f'map {m}: {len(polys)} buildings, IoU {iou:.3f}\nred = polygons written to .oda/.shp, '
                            f'blue star = Tx ({x_m:.1f}, {y_m:.1f})', fontsize=9)
            ax[0].set_xlabel('x [m]'); ax[0].set_ylabel('y [m]')
            hr4 = os.path.join(ref_dir, f'{m}_{t}_IRT4HighRes.png')
            if os.path.exists(hr4):
                ax[1].imshow(cv2.imread(hr4, cv2.IMREAD_GRAYSCALE), cmap='viridis', extent=[0, W, 0, H])
                ax[1].plot([x_m], [y_m], 'r*', ms=14)
                ax[1].set_title(f'dataset IRT4HighRes, map {m} tx {t} (for orientation check)', fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, f'preview_{m}.png'), dpi=110)
            plt.close(fig)
        except Exception as ex:
            print('(预览图跳过:', ex, ')')
        nc = [len(p) for p in polys]
        d = dict(c)
        d.update({'lab': lab, 'x': x_m, 'y': y_m, 'nb': len(polys), 'iou': iou, 'nc_mean': float(np.mean(nc)),
                  'nc_max': int(np.max(nc)), 'nfb': nfb})
        info.append(d)
        print(f"    墙面数 {c['walls']} (第 {c['pct_w']:.0f} 百分位); 旧数据 4 阶补出信号面积 {c['B_old']*100:.1f}% "
              f"(第 {c['pct_B']:.0f} 百分位); HighRes 多层遮挡区平均 Δ {c['dHR_o2']:.2f} dB (第 {c['pct_d']:.0f} 百分位); "
              f"多层遮挡区占街道 {c['o2_share']*100:.1f}%")
        print(f'[{lab}] map {m} tx {t}: 建筑 {len(polys)} 个 (平均 {np.mean(nc):.1f} 角点, 回退 {nfb}), '
              f'建筑占比 {binary.mean()*100:.1f}%, 光栅化 IoU {iou:.3f}, 发射机 ({x_m:.2f}, {y_m:.2f}) m')

    # 计时表
    A, B = info[0], info[1]
    runs = [('A', A, 'P100', '100', 'on', '-', '-', '-'), ('A', A, 'P10', '10', 'on', '-', '-', '-'),
            ('A', A, 'R2@P100', '100', 'on', '2', '2', '2'), ('A', A, 'R4@P100', '100', 'on', '4', '4', '4'),
            ('A', A, 'R2@P10', '10', 'on', '2', '2', '2'), ('A', A, 'R4@P10', '10', 'on', '4', '4', '4'),
            ('A', A, 'R1@P100 (可选)', '100', 'on', '1', '1', '1'),
            ('B', B, 'P100', '100', 'on', '-', '-', '-'), ('B', B, 'P10', '10', 'on', '-', '-', '-'),
            ('B', B, 'R2@P100', '100', 'on', '2', '2', '2'), ('B', B, 'R4@P10', '10', 'on', '4', '4', '4')]
    with open(os.path.join(a.out, 'timing_results.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['图', 'map', 'tx', '步骤', '墙/棱切分 [m]', 'Multiple Interactions', '最大反射', '最大绕射',
                    '最大交互(总)', '秒表用时 [s]', '软件显示用时 [s]', '导出文件名', '备注'])
        for lab, d, step, tile, mi, r, df, tot in runs:
            fn = '' if step.startswith('P') else f"{lab}_{step.split(' ')[0].replace('@', '_')}.txt"
            w.writerow([lab, d['m'], d['t'], step, tile, mi, r, df, tot, '', '', fn, ''])
    write_readme(a.out, A, B)
    print(f'\n完成. 数据包: {a.out}  —— 整个文件夹拷到笔记本, 按 README_步骤.md 操作。')


def write_readme(out, A, B):
    s = f"""# WinProp 手动计时：操作步骤

目的：在真实的 WinProp 引擎里，测出数据集几档仿真设置各要多少时间。
**比例比绝对时间重要**，所以用轻薄本测完全可以。全程只改"切分长度"和"交互次数"两项，其余保持默认、前后一致。

## 0. 两张图和发射机（已替你选好）

| 图 | 地图编号 | 发射机编号 | 发射机坐标 x, y [m] | 高度 | 建筑数 | 建筑占比 |
|---|---|---|---|---|---|---|
| A（复杂度中等） | {A['m']} | {A['t']} | {A['x']:.2f}, {A['y']:.2f} | 1.5 m | {A['nb']} | {A['frac']*100:.1f}% |
| B（偏复杂） | {B['m']} | {B['t']} | {B['x']:.2f}, {B['y']:.2f} | 1.5 m | {B['nb']} | {B['frac']*100:.1f}% |

为什么选这两张：候选是测试集里四档数据都有的 140 个（图, 发射机）对，先只保留"2 阶和 4 阶差别明显"的
（旧数据里 4 阶补出信号的面积、HighRes 里多层遮挡区的平均 Δ，两项都不低于中位数），再按 IRT 成本的主要决定因素
——墙面数——挑一张代表性的（A，接近中位数）和一张偏复杂的（B，接近 85% 分位）。

| 图 | 墙面数（百分位） | 旧数据 4 阶补出信号面积（百分位） | HighRes 多层遮挡区平均 Δ（百分位） |
|---|---|---|---|
| A | {A['walls']}（{A['pct_w']:.0f}） | {A['B_old']*100:.1f}%（{A['pct_B']:.0f}） | {A['dHR_o2']:.2f} dB（{A['pct_d']:.0f}） |
| B | {B['walls']}（{B['pct_w']:.0f}） | {B['B_old']*100:.1f}%（{B['pct_B']:.0f}） | {B['dHR_o2']:.2f} dB（{B['pct_d']:.0f}） |

`selection_check.png` 直观展示两张图四档数据和两种 Δ 的样子，跑完 WinProp 后可以拿来对照。

坐标系：单位米，原点在 256 m × 256 m 地图的**左下角**，y 轴向上。所有楼高 25 m。
`preview_XXX.png` 左图是要导入的建筑轮廓和发射机位置，导入 WallMan 后应当长得一样（不镜像、不旋转）。

## 1. WallMan：导入建筑（每张图一次）

1. 打开 WallMan → **File → Convert Urban Database**。
2. 格式选 **WinProp Urban Buildings ASCII (*.oda)**，源文件选 `map_{A['m']}.oda`，目标保存为 `map_{A['m']}.odb`。
   不要勾选任何简化（simplification）选项。
3. 打开转换好的 `.odb`，核对三件事：建筑数是 {A['nb']} 个；随便点一栋楼，高度 25 m、类型 standard；形状与 `preview_{A['m']}.png` 一致。
4. **如果 .oda 转换报错或形状不对**：改选格式 **ArcView Shape (*.shp)**，源文件选 `map_{A['m']}.shp`，高度字段选 `HEIGHT`。
5. 对 B 图（`map_{B['m']}`）重复一遍。

## 2. WallMan：预处理（每张图两次：P100 和 P10）

1. **File → New Project**，选 `map_XXX.odb`。
2. **Preprocessing → Edit Preprocessing Parameters**：
   - 模型选 **3D Intelligent Ray Tracing (IRT)**；
   - 预测高度 **1.5 m**，分辨率 **1 m**；
   - 区域：左下 (0, 0)，右上 (256, 256)；
   - **IRT 页**：Subdivision of Walls 水平、垂直都填 **100**（P100）或 **10**（P10）；Subdivision of Wedges 水平、垂直填同样的值；
     勾选 **Multiple Interactions between objects included**；Spheric Zone 不启用；其余默认。
3. **Preprocessing → Compute Current Project**，文件名分别存为 `map_XXX_P100` 和 `map_XXX_P10`。
4. **计时**：从点 Compute 开始用手机秒表计到完成，填进 `timing_results.csv` 的"秒表用时"；消息窗口如果显示了用时，也填进"软件显示用时"，并截图。
5. 第一次做 P100 时，把 IRT 页的参数对话框**截一张图**。

## 3. ProMan：预测（交互次数是唯一变量）

1. **File → New Project → Urban**，数据库选上一步生成的预处理文件（P100 或 P10）。
2. 项目参数：频率 **5900 MHz**；预测区域 (0, 0) 到 (256, 256)；分辨率 1 m；高度 1.5 m。
3. 传播模型选 **3D Intelligent Ray Tracing**，在交互次数设置里：
   - **R2**：最大反射 2、最大绕射 2、最大交互总数 2；
   - **R4**：最大反射 4、最大绕射 4、最大交互总数 4；
   - **R1（可选）**：1、1、1；
   - 其他（计算模式、散射、地面反射、断点等）保持默认，所有运行完全一致。第一次设置时把这个对话框**截一张图**。
4. 发射机（Set Site）：坐标按第 0 节的表，高度 1.5 m，功率 23 dBm，天线选**各向同性（isotropic / omni）**。
5. 点计算，同样**秒表计时 + 截图完成消息**。
6. **导出结果**：File → Export → Export data (Area) → ASCII（各版本菜单名可能略有不同），结果选 **Path Loss**，
   文件名按 `timing_results.csv` 里"导出文件名"一列（例如 `A_R2_P100.txt`）。

## 4. 要跑哪几次（共 4 次预处理 + 6 次预测，第 7 次可选）

| 图 | 预处理 | 预测 | 对应数据集里的哪一档 |
|---|---|---|---|
| A | P100 | R2 | 旧 IRT2 的同类设置（L3 的廉价端） |
| A | P100 | R4 | 旧 IRT4 |
| A | P10 | R2 | IRT2HighRes（L2 的廉价端） |
| A | P10 | R4 | IRT4HighRes（L3、L2 的昂贵端） |
| A | P100 | R1（可选） | 用来判断旧 IRT2 到底是"最多 1 次交互"还是"最多 2 次" |
| B | P100 | R2 | 廉价端，复核比例 |
| B | P10 | R4 | 昂贵端，复核比例 |

预处理只和建筑、切分有关，与发射机无关；数据集每张图有 80 个发射机共用一次预处理，所以预处理时间和每个发射机的预测时间要**分开记**。

## 5. 发回给我

1. 填好的 `timing_results.csv`；
2. 所有导出的 ASCII 结果文件（`A_R2_P100.txt` 等）；
3. 三张截图：WallMan 的 IRT 参数页、ProMan 的交互次数对话框、任意一次计算完成的消息窗口；
4. 笔记本的 CPU 型号、核心/线程数，WinProp 版本号。

菜单名对不上、或者某一步报错，直接把那个窗口截图发我。
"""
    with open(os.path.join(out, 'README_步骤.md'), 'w', encoding='utf-8') as f:
        f.write(s)


if __name__ == '__main__':
    main()
