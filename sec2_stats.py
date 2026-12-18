# -*- coding: utf-8 -*-
r"""
sec2_stats.py  —— 并行任务: 在完整测试集上重算论文 §2 的 Δ 刻画 (L3 主线 + L2 辅线), 并出新图 1
==========================================================================================
放到:  D:\paper2\code_working\mycode20261126\sec2_stats.py
运行 (PowerShell, 可以和 GPU 训练同时跑, 只用 CPU):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe sec2_stats.py
预计 3-6 分钟.  输出 (同目录): sec2_stats_report.txt  fig_sec2.png   —— 跑完把这两个发给我

读的是 pack_data.py 打包好的 E:\data\packed (含已算好的测试集遮挡深度 occ_test.npy, 不用重算)。
对每条阶梯 (L3: 旧IRT2 -> IRT4HR;  L2: IRT2HR -> IRT4HR), 在 5600 对测试样本的街道像素上:
  1. 按遮挡深度 o=0 / 1 / >=2 分层: 面积占比, 平均Δ, 平均|Δ|, RMSE, 分位数, 符号统计
  2. 四类像素, 两种口径: 阈值=0 (有无路径) 与 阈值=-127 dB (噪底)
        A 都无   B 仅高保真有 (廉价仿真报"无信号")   C 都有   D 仅廉价有
     并给出 B 类占全部街道面积的比例 —— 即 "廉价仿真错报为无信号" 的面积, 论文的动机数字
  3. Spearman(|Δ|, o) 与 Spearman(|Δ|, |∇M_高保真|)  (每图抽 500 像素)
  4. 负 Δ 出现在哪: 离发射机距离 x 是否贴近建筑
  5. 新图 1: 每条阶梯一行, (a) 各层 Δ 分布箱线图 (箱=四分位, 须=5-95 分位, 菱形=均值)
             (b) 各层四类像素占比 (阈值=0 口径, 与旧论文图 1 相同)
所有 Δ 用 8 比特整数直方图统计, 1 级 = 100/255 = 0.392 dB, 无浮点误差。
"""
import os, time, argparse
import numpy as np

SIZE, NB = 256, 511
LV = 100.0 / 255.0
FLOOR_U8 = 51                      # -127 dB 在 [-147,-47] 上的归一化值 0.2 -> 0.2*255 = 51
LADDERS = {'L3': ('old2', 'hr4', 'cheap IRT2 (100 m tile) -> IRT4HR'),
           'L2': ('hr2', 'hr4', 'IRT2HR -> IRT4HR')}
STRATA = ['o=0', 'o=1', 'o>=2']
_YY, _XX = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)


def spearman(a, b):
    try:
        from scipy.stats import spearmanr
        return float(spearmanr(a, b).correlation)
    except Exception:
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        return float(np.corrcoef(ra, rb)[0, 1])


def near_building(bm, r=2):
    p = np.pad(bm, r, mode='constant')
    out = np.zeros_like(bm)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= p[r + dy:r + dy + SIZE, r + dx:r + dx + SIZE]
    return out


class Acc:
    DB = [0, 50, 100, 150, 1e9]

    def __init__(self):
        self.hist = np.zeros((3, NB), np.int64)
        self.cls0 = np.zeros((3, 4), np.int64)
        self.clsF = np.zeros((3, 4), np.int64)
        self.neg = np.zeros((4, 2, 3), np.int64)
        self.sa, self.so, self.sg = [], [], []
        self.n_img = 0

    def add(self, lo, hi, street, occ, ty, tx, rng, px):
        d = hi.astype(np.int16) - lo.astype(np.int16)
        self.n_img += 1
        for o in range(3):
            m = street & (occ == o)
            if not m.any():
                continue
            self.hist[o] += np.bincount(d[m] + 255, minlength=NB)
            for cls, thr in ((self.cls0, 0), (self.clsF, FLOOR_U8)):
                a2, a4 = lo[m] > thr, hi[m] > thr
                cls[o] += [int((~a2 & ~a4).sum()), int((~a2 & a4).sum()),
                           int((a2 & a4).sum()), int((a2 & ~a4).sum())]
        idx = np.flatnonzero(street.ravel())
        if idx.size:
            gy, gx = np.gradient(hi.astype(np.float32))
            g = np.sqrt(gx * gx + gy * gy) * LV
            pick = rng.choice(idx, size=min(px, idx.size), replace=False)
            self.sa.append(np.abs(d.ravel()[pick]).astype(np.float32) * LV)
            self.so.append(occ.ravel()[pick])
            self.sg.append(g.ravel()[pick])
        dist = np.sqrt((_YY - ty) ** 2 + (_XX - tx) ** 2)
        nb = near_building(~street)
        for k in range(4):
            dm = street & (dist >= self.DB[k]) & (dist < self.DB[k + 1])
            for e in (0, 1):
                s = dm & (nb == bool(e))
                if s.any():
                    self.neg[k, e] += [int(s.sum()), int((d[s] <= -4).sum()), int((d[s] < 0).sum())]


def hist_stats(h):
    n = max(h.sum(), 1)
    dv = (np.arange(NB) - 255) * LV
    c = np.cumsum(h)

    def q(p):
        return float(dv[min(np.searchsorted(c, p * c[-1]), NB - 1)])
    ah = np.zeros(256, np.int64)
    for k in range(NB):
        ah[abs(k - 255)] += h[k]
    ca = np.cumsum(ah)

    def qa(p):
        return float(np.searchsorted(ca, p * ca[-1]) * LV)
    return {'n': int(h.sum()), 'mean': float((h * dv).sum() / n), 'mabs': float((h * np.abs(dv)).sum() / n),
            'rmse': float(np.sqrt((h * dv ** 2).sum() / n)), 'p5': q(.05), 'p25': q(.25), 'p50': q(.5),
            'p75': q(.75), 'p95': q(.95), 'a50': qa(.5), 'a90': qa(.9), 'a99': qa(.99),
            'zero': float(h[255] / n * 100), 'neg': float(h[:255].sum() / n * 100),
            'neg125': float(h[:255 - 3].sum() / n * 100), 'gt1': float(h[dv > 1.0].sum() / n * 100),
            'lt1': float(h[dv < -1.0].sum() / n * 100), 'e2': float((h * dv ** 2).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packed', default=r'E:\data\packed')
    ap.add_argument('--px_per_img', type=int, default=500)
    ap.add_argument('--max_pairs', type=int, default=0)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    fh = open(os.path.join(here, 'sec2_stats_report.txt'), 'w', encoding='utf-8')

    def log(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        fh.write(s + '\n'); fh.flush()

    t0 = time.time()
    L = lambda f, mm=False: np.load(os.path.join(a.packed, f + '.npy'), mmap_mode='r' if mm else None)
    pairs, tx, bld = L('pairs'), L('tx'), L('bld')
    test_idx, occ_test = L('test_idx'), L('occ_test', True)
    gains = {k: L('gain_' + k, True) for k in ('old2', 'hr2', 'hr4')}
    n = len(test_idx) if a.max_pairs <= 0 else min(a.max_pairs, len(test_idx))
    log('=' * 84)
    log('sec2_stats  ', time.strftime('%Y-%m-%d %H:%M'), f'  测试集 {n} 对 (70 张图 x 80 个发射机), 街道像素')
    log('=' * 84)
    rng = np.random.default_rng(0)
    acc = {k: Acc() for k in LADDERS}
    for j in range(n):
        k = int(test_idx[j])
        street = bld[pairs[k, 0]] == 0
        occ = np.asarray(occ_test[j])
        hi = np.asarray(gains['hr4'][k])
        ty, txx = float(tx[k, 0]), float(tx[k, 1])
        for name, (lo_k, _, _) in LADDERS.items():
            acc[name].add(np.asarray(gains[lo_k][k]), hi, street, occ, ty, txx, rng, a.px_per_img)
        if (j + 1) % 700 == 0:
            el = time.time() - t0
            log(f'  ...{j+1}/{n}  已用 {el/60:.1f} 分, 预计还需 {el/(j+1)*(n-j-1)/60:.1f} 分')

    figdata = {}
    for name, (_, _, desc) in LADDERS.items():
        A = acc[name]
        st = [hist_stats(A.hist[o]) for o in range(3)]
        tot = hist_stats(A.hist.sum(0))
        area = A.hist.sum(1)
        e_tot = max(tot['e2'], 1e-9)
        log(f'\n=== {name}: {desc}   ({A.n_img} 对, 街道像素 {int(area.sum()):,}) ===')
        log(f"{'层':<8}{'面积%':>7}{'均Δ':>7}{'均|Δ|':>7}{'RMSE':>7}{'|Δ|P50':>8}{'P90':>7}{'P99':>7}"
            f"{'Δ=0%':>7}{'Δ<0%':>7}{'Δ<-1.25%':>10}{'Δ>1%':>7}{'能量%':>7}")
        for o in range(3):
            s = st[o]
            log(f"{STRATA[o]:<8}{100*area[o]/area.sum():>7.1f}{s['mean']:>7.2f}{s['mabs']:>7.2f}{s['rmse']:>7.2f}"
                f"{s['a50']:>8.2f}{s['a90']:>7.2f}{s['a99']:>7.2f}{s['zero']:>7.1f}{s['neg']:>7.2f}{s['neg125']:>10.2f}"
                f"{s['gt1']:>7.1f}{100*s['e2']/e_tot:>7.1f}")
        log(f"{'全部':<8}{100.0:>7.1f}{tot['mean']:>7.2f}{tot['mabs']:>7.2f}{tot['rmse']:>7.2f}{tot['a50']:>8.2f}"
            f"{tot['a90']:>7.2f}{tot['a99']:>7.2f}{tot['zero']:>7.1f}{tot['neg']:>7.2f}{tot['neg125']:>10.2f}{tot['gt1']:>7.1f}")
        for lab, cls in (('阈值=0 (有无路径)', A.cls0), ('阈值=-127 dB (噪底)', A.clsF)):
            log(f'  四类像素, {lab}  (行内 %;  A都无  B仅高保真有  C都有  D仅廉价有)')
            for o in range(3):
                r = cls[o]; s = max(r.sum(), 1)
                log(f'     {STRATA[o]:<6}' + ''.join(f'{c}:{100*v/s:6.2f}  ' for c, v in zip('ABCD', r)))
            log(f'     -> B 类占全部街道面积 {100*cls[:, 1].sum()/max(cls.sum(),1):.2f} % '
                f'(廉价仿真报"无信号"、高保真有信号);  A 类 {100*cls[:, 0].sum()/max(cls.sum(),1):.2f} %')
        sa, so, sg = np.concatenate(A.sa), np.concatenate(A.so), np.concatenate(A.sg)
        log(f'  Spearman(|Δ|, o) = {spearman(sa, so):.3f}    Spearman(|Δ|, |∇M_高保真|) = {spearman(sa, sg):.3f}'
            f'    (抽样 {sa.size:,} 像素)')
        log('  负 Δ 的位置: Δ<-1.25 dB 占比 % / Δ<0 占比 %  (行: 离发射机距离 px; 列: 远离建筑 / 贴近建筑<=2px)')
        for k in range(4):
            lab = f"{Acc.DB[k]}-{Acc.DB[k+1] if Acc.DB[k+1] < 1e8 else 'inf'}"
            row = f'     {lab:<9}'
            for e in (0, 1):
                nn, nb_, ng = A.neg[k, e]
                row += f'{100*nb_/max(nn,1):8.2f} / {100*ng/max(nn,1):<6.2f}'
            log(row)
        figdata[name] = (desc, st, A.cls0)

    log(f'\n总用时 {(time.time()-t0)/60:.1f} 分钟')
    fh.close()

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(figdata), 2, figsize=(12, 4.3 * len(figdata)))
        axes = np.atleast_2d(axes)
        labels = ['unobstructed\n(o = 0)', 'singly occluded\n(o = 1)', 'multiply occluded\n(o ≥ 2)']
        colors = {'A': '0.85', 'B': '#c8641e', 'C': '#8fa8d8', 'D': '0.55'}
        for r, (name, (desc, st, cls0)) in enumerate(figdata.items()):
            ax = axes[r, 0]
            stats = [{'whislo': s['p5'], 'q1': s['p25'], 'med': s['p50'], 'q3': s['p75'], 'whishi': s['p95'],
                      'mean': s['mean'], 'label': labels[o]} for o, s in enumerate(st)]
            ax.bxp(stats, showmeans=True, showfliers=False, widths=0.45,
                   meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='k', markersize=6))
            for o, s in enumerate(st):
                ax.annotate(f"{s['mean']:.2f}", (o + 1.27, s['mean']), fontsize=9, va='center')
            ax.axhline(0, color='0.6', lw=0.8)
            ax.set_ylabel('fidelity gap Δ (dB)')
            ax.set_title(f'({chr(97 + 2*r)}) {name}: {desc} — distribution of Δ', fontsize=10)
            ax.grid(axis='y', alpha=.3)
            ax = axes[r, 1]
            bottom = np.zeros(3)
            for ci, c in enumerate('ABCD'):
                v = np.array([100 * cls0[o, ci] / max(cls0[o].sum(), 1) for o in range(3)])
                ax.bar(range(3), v, bottom=bottom, color=colors[c], edgecolor='k', lw=0.5,
                       hatch='//' if c == 'D' else None,
                       label={'A': 'A: neither', 'B': 'B: high-fidelity only', 'C': 'C: both',
                              'D': 'D: cheap only'}[c])
                if c == 'B':
                    for o in range(3):
                        if v[o] > 2:
                            ax.text(o, bottom[o] + v[o] / 2, f'{v[o]:.1f}%', ha='center', va='center',
                                    fontsize=9, color='white')
                bottom += v
            ax.set_xticks(range(3)); ax.set_xticklabels(labels)
            ax.set_ylabel('share of street pixels (%)'); ax.set_ylim(0, 100)
            ax.set_title(f'({chr(98 + 2*r)}) {name}: pixel classes per stratum', fontsize=10)
            ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(here, 'fig_sec2.png'), dpi=130)
        print('图已写入 fig_sec2.png')
    except Exception as ex:
        print(f'(画图跳过: {ex})')


if __name__ == '__main__':
    main()
