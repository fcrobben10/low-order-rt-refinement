# -*- coding: utf-8 -*-
r"""
pack_data.py  —— 第三步: 把 PNG 打包成 npy (一次性), 同时出一张 Δ 示意图
===========================================================================
放到:  D:\paper2\code_working\mycode20261126\pack_data.py
运行 (PowerShell):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe pack_data.py
可选参数:  --out E:\data\packed   --workers 8
预计 10-25 分钟 (CPU + 磁盘); 需要输出盘约 12 GB 空闲 (脚本会先检查)。
报告写到同目录 pack_report.txt; 示意图写到同目录 delta_examples.png。
跑完把这两个文件发给我。

输出目录 (默认 E:\data\packed) 里的文件, 后续所有训练/评估脚本都读它们:
  pairs.npy      (N,2)  int32   每行 (地图编号, 发射机编号), N=56080, 按 (m,t) 排序
  split.npy      (N,)   uint8   0=train 1=val 2=test  (最后70张图=test, 再往前70张=val)
  tx.npy         (N,2)  int16   发射机像素位置 (y,x), 取自 antennas 图的最亮点
  bld.npy        (701,256,256) uint8  建筑掩膜 (1=建筑), 以地图编号为下标
  gain_old2.npy  (N,256,256) uint8  旧 IRT2 (100 m tile, 反射/绕射二选一)
  gain_hr2.npy   (N,256,256) uint8  IRT2HighRes
  gain_hr4.npy   (N,256,256) uint8  IRT4HighRes
  old4.npy       (1402,256,256) uint8 旧 IRT4;  old4_idx.npy (1402,) 它们在 pairs 里的下标
  test_idx.npy   (5600,)  测试集在 pairs 里的下标;  occ_test.npy (5600,256,256) uint8 遮挡深度 min(o,2)
  val_sub_idx.npy(560,)   验证子集 (每图 8 个发射机) 下标;  occ_val.npy (560,256,256)
  meta.json      说明
遮挡深度的射线步进与 strata_compare.py / geo_plot3.py 逐行一致。
"""
import os, re, sys, time, json, shutil, argparse
from collections import deque
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

SIZE = 256
NAME_RE = re.compile(r'^(\d+)_(\d+)\.png$')
IMG_CHUNK = 512
OCC_CHUNK = 64


# ------------------------------------------------------------------ 工作函数 (必须在模块顶层)
def u8(path):
    return np.asarray(Image.open(path).convert('L'), dtype=np.uint8)


def _load_chunk(paths):
    out = np.empty((len(paths), SIZE, SIZE), np.uint8)
    for i, p in enumerate(paths):
        out[i] = u8(p)
    return out


def _tx_chunk(paths):
    out = np.empty((len(paths), 2), np.int16)
    for i, p in enumerate(paths):
        a = u8(p)
        y, x = np.unravel_index(int(np.argmax(a)), a.shape)
        out[i] = (y, x)
    return out


def occlusion_count_map(bm, ty, tx):
    """与 strata_compare.py / geo_plot3.py 逐行一致; 返回 min(o, 2)"""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    dy, dx = yy - ty, xx - tx
    dist = np.sqrt(dy ** 2 + dx ** 2)
    n_steps = max(8, int(float(dist.max())))
    t = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float32)
    occ = np.zeros((SIZE, SIZE), dtype=np.int32)
    prev_in = np.zeros((SIZE, SIZE), dtype=bool)
    b8 = bm.astype(np.uint8)
    for k in range(1, len(t)):
        iy = np.clip((ty + dy * t[k]).round().astype(np.int32), 0, SIZE - 1)
        ix = np.clip((tx + dx * t[k]).round().astype(np.int32), 0, SIZE - 1)
        cur_in = b8[iy, ix] > 0
        occ += (cur_in & (~prev_in)).astype(np.int32)
        prev_in = cur_in
    return np.minimum(occ, 2).astype(np.uint8)


def _occ_chunk(args):
    bms, txs = args
    out = np.empty((len(txs), SIZE, SIZE), np.uint8)
    for i in range(len(txs)):
        out[i] = occlusion_count_map(bms[i] > 0, int(txs[i, 0]), int(txs[i, 1]))
    return out


# ------------------------------------------------------------------ 小工具
def find_png_dir(root):
    best, bn = None, 0
    for dp, _, fns in os.walk(root):
        n = sum(1 for f in fns if NAME_RE.match(f))
        if n > bn:
            best, bn = dp, n
    return best


def list_pairs(d):
    s = set()
    for f in os.listdir(d):
        m = NAME_RE.match(f)
        if m:
            s.add((int(m.group(1)), int(m.group(2))))
    return s


def ordered_map(ex, fn, items, window):
    """按顺序返回结果, 同时限制在途任务数, 避免内存堆积"""
    it = iter(items)
    q = deque()
    try:
        for _ in range(window):
            q.append(ex.submit(fn, next(it)))
    except StopIteration:
        pass
    while q:
        f = q.popleft()
        yield f.result()
        try:
            q.append(ex.submit(fn, next(it)))
        except StopIteration:
            pass


def make_figure(a, d2, d4, old2, bld_dir, pairs, split, out_png, log):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as ex:
        log(f'   (matplotlib 不可用, 跳过示意图: {ex})')
        return
    rng = np.random.default_rng(1)
    test_idx = np.flatnonzero(split == 2)
    pick = rng.choice(test_idx, size=4, replace=False)
    fig, axes = plt.subplots(4, 5, figsize=(17, 13.8))
    titles = ['old IRT2 (100 m tile)', 'IRT2HighRes', 'IRT4HighRes',
              'Δ = IRT4HR − old IRT2   (±25 dB)', 'Δ = IRT4HR − IRT2HR   (±10 dB)']
    for r, k in enumerate(pick):
        m, t = int(pairs[k, 0]), int(pairs[k, 1])
        a2o = u8(os.path.join(old2, f'{m}_{t}.png')) / 255.0
        a2n = u8(os.path.join(d2, f'{m}_{t}.png')) / 255.0
        a4n = u8(os.path.join(d4, f'{m}_{t}.png')) / 255.0
        bm = u8(os.path.join(bld_dir, f'{m}.png')) >= 128
        panels = [(a2o, 'viridis', 0, 1), (a2n, 'viridis', 0, 1), (a4n, 'viridis', 0, 1),
                  (np.ma.masked_where(bm, (a4n - a2o) * 100), 'RdBu_r', -25, 25),
                  (np.ma.masked_where(bm, (a4n - a2n) * 100), 'RdBu_r', -10, 10)]
        for c, (img, cmap, lo, hi) in enumerate(panels):
            cm = plt.get_cmap(cmap).copy()
            cm.set_bad('0.7')
            ax = axes[r, c]
            ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=11)
            if c == 0:
                ax.set_ylabel(f'map {m}  tx {t}', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    log(f'   示意图已写入 {out_png}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--irt2_hr', default=r'E:\data\IRT2HighRes')
    ap.add_argument('--irt4_hr', default=r'E:\data\IRT4HighRes')
    ap.add_argument('--rms', default=r'D:\paper1\RadioMapSeer')
    ap.add_argument('--out', default=r'E:\data\packed')
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--n_test_maps', type=int, default=70)
    ap.add_argument('--n_val_maps', type=int, default=70)
    ap.add_argument('--val_stride', type=int, default=10)
    ap.add_argument('--skip_fig', action='store_true')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    nw = a.workers or max(2, min(8, (os.cpu_count() or 4) - 1))

    here = os.path.dirname(os.path.abspath(__file__))
    fh = open(os.path.join(here, 'pack_report.txt'), 'w', encoding='utf-8')

    def log(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        fh.write(s + '\n'); fh.flush()

    t_all = time.time()
    log('=' * 78); log('pack_data  ', time.strftime('%Y-%m-%d %H:%M'), f'  workers={nw}'); log('=' * 78)

    d2, d4 = find_png_dir(a.irt2_hr), find_png_dir(a.irt4_hr)
    old2 = os.path.join(a.rms, 'gain', 'IRT2')
    old4d = os.path.join(a.rms, 'gain', 'IRT4')
    bld_dir = os.path.join(a.rms, 'png', 'buildings_complete')
    ant_dir = os.path.join(a.rms, 'png', 'antennas')
    for nm, p in (('IRT2HR', d2), ('IRT4HR', d4), ('旧IRT2', old2), ('旧IRT4', old4d),
                  ('建筑', bld_dir), ('天线', ant_dir)):
        ok = p is not None and os.path.isdir(p)
        log(f'   {"OK " if ok else "!! 缺"} {nm}: {p}')
        if not ok:
            sys.exit(1)

    pairs_set = list_pairs(d4)
    need = pairs_set - list_pairs(d2)
    need2 = pairs_set - list_pairs(old2)
    if need or need2:
        log(f'!! IRT2HR 缺 {len(need)} 个, 旧 IRT2 缺 {len(need2)} 个, 无法打包'); sys.exit(1)
    pairs = np.array(sorted(pairs_set), dtype=np.int32)
    N = len(pairs)
    maps = sorted(set(int(m) for m in pairs[:, 0]))
    n_te, n_va = a.n_test_maps, a.n_val_maps
    test_maps, val_maps = set(maps[-n_te:]), set(maps[-n_te - n_va:-n_te])
    split = np.zeros(N, np.uint8)
    split[np.isin(pairs[:, 0], list(val_maps))] = 1
    split[np.isin(pairs[:, 0], list(test_maps))] = 2
    log(f'   N={N} 对, {len(maps)} 张图; train {int((split==0).sum())} / val {int((split==1).sum())} '
        f'/ test {int((split==2).sum())}')

    idx_of = {(int(m), int(t)): i for i, (m, t) in enumerate(pairs)}
    old4_pairs = sorted(list_pairs(old4d))
    old4_pairs = [p for p in old4_pairs if p in idx_of]
    old4_idx = np.array([idx_of[p] for p in old4_pairs], dtype=np.int64)

    # 磁盘空间
    os.makedirs(a.out, exist_ok=True)
    n_test, n_val_sub = int((split == 2).sum()), len(np.flatnonzero(split == 1)[::a.val_stride])
    need_b = (3 * N + len(old4_pairs) + n_test + n_val_sub + len(maps)) * SIZE * SIZE
    free_b = shutil.disk_usage(a.out).free
    log(f'   需要约 {need_b/1e9:.1f} GB, {a.out} 所在盘空闲 {free_b/1e9:.1f} GB')
    if free_b < need_b * 1.05:
        log('!! 空间不够, 请用 --out 指到更大的盘'); sys.exit(1)

    meta_path = os.path.join(a.out, 'meta.json')
    if os.path.exists(meta_path) and not a.force:
        log(f'!! {a.out} 里已经有 meta.json (打包过了). 要重做请加 --force'); sys.exit(0)

    # 示意图 (先出, 不用等打包)
    if not a.skip_fig:
        log('\n[0] 示意图')
        make_figure(a, d2, d4, old2, bld_dir, pairs, split, os.path.join(here, 'delta_examples.png'), log)

    def P(d, k):
        return os.path.join(d, f'{int(pairs[k, 0])}_{int(pairs[k, 1])}.png')

    with ProcessPoolExecutor(max_workers=nw) as ex:
        # [1] 增益图三档
        for tag, d in (('old2', old2), ('hr2', d2), ('hr4', d4)):
            log(f'\n[1] 打包 gain_{tag}.npy')
            paths = [P(d, k) for k in range(N)]
            mm = np.lib.format.open_memmap(os.path.join(a.out, f'gain_{tag}.npy'), mode='w+',
                                           dtype=np.uint8, shape=(N, SIZE, SIZE))
            chunks = [paths[i:i + IMG_CHUNK] for i in range(0, N, IMG_CHUNK)]
            t0, k, nxt = time.time(), 0, 0.1
            for arr in ordered_map(ex, _load_chunk, chunks, nw * 2):
                mm[k:k + len(arr)] = arr
                k += len(arr)
                if k / N >= nxt:
                    el = time.time() - t0
                    log(f'   {100*k/N:5.1f} %   已用 {el/60:.1f} 分, 预计还需 {el/k*(N-k)/60:.1f} 分')
                    nxt += 0.1
            mm.flush(); del mm

        # [2] 旧 IRT4
        log(f'\n[2] 打包 old4.npy ({len(old4_pairs)} 对)')
        paths = [os.path.join(old4d, f'{m}_{t}.png') for m, t in old4_pairs]
        mm = np.lib.format.open_memmap(os.path.join(a.out, 'old4.npy'), mode='w+', dtype=np.uint8,
                                       shape=(len(paths), SIZE, SIZE))
        k = 0
        for arr in ordered_map(ex, _load_chunk, [paths[i:i + IMG_CHUNK] for i in range(0, len(paths), IMG_CHUNK)], nw * 2):
            mm[k:k + len(arr)] = arr; k += len(arr)
        mm.flush(); del mm
        np.save(os.path.join(a.out, 'old4_idx.npy'), old4_idx)

        # [3] 发射机位置
        log('\n[3] 发射机位置 tx.npy')
        paths = [os.path.join(ant_dir, f'{int(m)}_{int(t)}.png') for m, t in pairs]
        tx = np.concatenate(list(ordered_map(ex, _tx_chunk, [paths[i:i + 2048] for i in range(0, N, 2048)], nw * 2)))
        np.save(os.path.join(a.out, 'tx.npy'), tx)

        # [4] 建筑掩膜
        log('\n[4] 建筑掩膜 bld.npy')
        bld = np.zeros((max(maps) + 1, SIZE, SIZE), np.uint8)
        for m in maps:
            bld[m] = (u8(os.path.join(bld_dir, f'{m}.png')) >= 128).astype(np.uint8)
        np.save(os.path.join(a.out, 'bld.npy'), bld)

        # [5] 遮挡深度 (测试集全部 + 验证子集)
        for tag, idx in (('test', np.flatnonzero(split == 2)),
                         ('val', np.flatnonzero(split == 1)[::a.val_stride])):
            log(f'\n[5] 遮挡深度 occ_{tag}.npy  ({len(idx)} 对)')
            tasks = [(bld[pairs[idx[i:i + OCC_CHUNK], 0]], tx[idx[i:i + OCC_CHUNK]])
                     for i in range(0, len(idx), OCC_CHUNK)]
            mm = np.lib.format.open_memmap(os.path.join(a.out, f'occ_{tag}.npy'), mode='w+',
                                           dtype=np.uint8, shape=(len(idx), SIZE, SIZE))
            t0, k, nxt = time.time(), 0, 0.2
            for arr in ordered_map(ex, _occ_chunk, tasks, nw * 2):
                mm[k:k + len(arr)] = arr; k += len(arr)
                if k / len(idx) >= nxt:
                    el = time.time() - t0
                    log(f'   {100*k/len(idx):5.1f} %   已用 {el/60:.1f} 分, 预计还需 {el/k*(len(idx)-k)/60:.1f} 分')
                    nxt += 0.2
            mm.flush(); del mm
            np.save(os.path.join(a.out, 'test_idx.npy' if tag == 'test' else 'val_sub_idx.npy'), idx)

    np.save(os.path.join(a.out, 'pairs.npy'), pairs)
    np.save(os.path.join(a.out, 'split.npy'), split)

    # [6] 校验: 随机抽 30 对, 三档 + 旧IRT4 逐像素对比 PNG, 发射机位置对比
    log('\n[6] 校验')
    rng = np.random.default_rng(0)
    gm = {t: np.load(os.path.join(a.out, f'gain_{t}.npy'), mmap_mode='r') for t in ('old2', 'hr2', 'hr4')}
    dirs = {'old2': old2, 'hr2': d2, 'hr4': d4}
    bad = 0
    for k in rng.choice(N, size=30, replace=False):
        for t in ('old2', 'hr2', 'hr4'):
            if not np.array_equal(gm[t][k], u8(P(dirs[t], k))):
                bad += 1
        if tuple(tx[k]) != tuple(np.unravel_index(int(np.argmax(u8(os.path.join(ant_dir, f'{int(pairs[k,0])}_{int(pairs[k,1])}.png')))), (SIZE, SIZE))):
            bad += 1
    o4 = np.load(os.path.join(a.out, 'old4.npy'), mmap_mode='r')
    for j in rng.choice(len(old4_pairs), size=10, replace=False):
        m, t = old4_pairs[j]
        if not np.array_equal(o4[j], u8(os.path.join(old4d, f'{m}_{t}.png'))):
            bad += 1
    log(f'   抽查 30+10 对, 不一致 {bad} 处 {"(通过)" if bad == 0 else "!! 有问题"}')

    json.dump({'N': int(N), 'size': SIZE, 'DB': 100.0, 'n_maps': len(maps),
               'split_rule': f'last {n_te} maps = test, previous {n_va} = val, rest = train',
               'n_train': int((split == 0).sum()), 'n_val': int((split == 1).sum()), 'n_test': int((split == 2).sum()),
               'val_stride': a.val_stride, 'old4_pairs': len(old4_pairs),
               'noise_floor_01': 0.2, 'time': time.strftime('%Y-%m-%d %H:%M'),
               'sources': {'irt2_hr': d2, 'irt4_hr': d4, 'rms': a.rms}},
              open(meta_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    sizes = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out)) / 1e9
    log(f'\n完成. 输出目录 {a.out}  共 {sizes:.1f} GB.  总用时 {(time.time()-t_all)/60:.1f} 分钟')
    fh.close()


if __name__ == '__main__':
    main()
