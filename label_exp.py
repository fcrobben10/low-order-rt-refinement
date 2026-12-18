# -*- coding: utf-8 -*-
r"""
label_exp.py —— 标签实验: 用精修图当标签训练只用几何的网络, 与真四阶标签的对照比较      版本 v1 (2026-12-14)
=========================================================================================
放到:  D:\paper2\code_working\mycode20261126\label_exp.py
依赖 (都已存在): train_unified3.py  run_batch4.py  eval_final2.py
       runs\L2_ours_x1f_d16_n36000_s0\best.pth   1/16 标签训出的精修网络 (当"老师", 生成标签)
       runs\L3_ours_x1f_np_n36000_s0\best.pth    真四阶标签训出的只用几何网络 (对照)
       runs\L2_ours_x1f_n36000_s0\best.pth       主精修网络 (测试集上的参照)
       paper_assets\cdf.npz                       (hist 步骤用)
设计 (与已有结果逐项可比):
  学生 = 只用几何的 ours (ours_x1f_np), 与对照同结构、同种子 0、同 36000 步、同优化器、同 batch 顺序。
  唯一的变化是训练标签, 模拟"只花 1/16 的四阶预算造一个完整训练集":
    1/16 精修网络自己的 36 张训练图 -> 用真 IRT4HR (这些标签本来就要跑)
    其余 525 张训练图              -> 用该精修网络对 IRT2HR 的输出 (量化到 8 比特, 与数据集存法一致)
  验证子集 (560 对) 与选模型规则不变, 仍用真 IRT4HR; 这 560 对本来就计入回本点。
  测试集只在 eval 步骤用, 学生与对照用同一段代码在真 IRT4HR 上评估。
运行 (PowerShell):
    cd D:\paper2\code_working\mycode20261126
    D:\paper2\.venv\Scripts\python.exe label_exp.py --smoke                       先试跑, 约 2 分钟
    D:\paper2\.venv\Scripts\python.exe label_exp.py --stages hist,train,eval      正式, 约 1.5-2 小时
步骤:
  hist   只读 paper_assets\cdf.npz: |误差| < 0.4 dB (约一个灰度级) 的街道像素占比; CPU, 几秒
  train  训练学生; GPU, 约 1.5 小时 (每步多一次老师前向); 中断后再运行会从 last.pth 接着训
  eval   测试集: 廉价档 / 两个精修网络 / 对照 / 学生, 含"一个灰度级以内"的精确占比; GPU, 约 5 分钟
输出: label_exp\ (新建文件夹; 报告文件名带时间, 不覆盖任何已有文件)
"""
import os, sys, json, time, random, argparse, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import train_unified3 as T
import eval_final2 as E2
from run_batch4 import CFG, make_argv

STEPS, SEED, PACKED = 36000, 0, r'E:\data\packed'
GRAY = 1.0 / 255.0                     # 一个灰度级 (归一化单位) = 0.392 dB


def P(*x):
    print(*x, flush=True)


def run_args(cfg, ladder, steps):
    return T.parse_args(make_argv(CFG[cfg], ladder, steps, SEED, PACKED, T.CODE_DIR))


def load_net(cfg, ladder, dev):
    args = run_args(cfg, ladder, STEPS)
    path = os.path.join(HERE, 'runs', T.run_name(args), 'best.pth')
    if not os.path.exists(path):
        raise Exception(f'缺检查点: {path}')
    r = T.Runner(args.model, args.mode, args.res, dev, args.geo, args.prior)
    r.net.load_state_dict(T.tload(path, dev))
    r.eval()
    return r


# ============================================================================ hist
def stage_hist():
    p = os.path.join(HERE, 'paper_assets', 'cdf.npz')
    if not os.path.exists(p):
        raise Exception(f'缺文件: {p}')
    cdf = np.load(p)
    lines = ['[hist] |误差| < 0.4 dB (约一个灰度级 0.39 dB) 的街道像素占比 %  (种子 0 的直方图, 0.1 dB 一格)']
    for key in cdf.files:
        H = cdf[key].astype(np.float64)
        s = [100 * H[k, :4].sum() / max(H[k].sum(), 1) for k in range(4)]
        lines.append(f'   {key:<12}  o=0 {s[0]:6.2f}  o=1 {s[1]:6.2f}  o>=2 {s[2]:6.2f}  全部 {s[3]:6.2f}')
    return lines


# ============================================================================ train
def hybrid_labels(teacher, b, labeled):
    """返回新张量: 有四阶标签的对用真 IRT4HR, 其余用老师 (精修网络) 的输出, 量化到 8 比特"""
    with torch.no_grad():
        ref = teacher.predict(b).clamp(0, 1)
    ref = torch.round(ref * 255.0) / 255.0
    return torch.where(labeled.view(-1, 1, 1, 1), b['hi'], ref)


def stage_train(out, dev, steps, eval_every, n_val):
    sdir = os.path.join(out, 'student_pseudo16')
    if os.path.exists(os.path.join(sdir, 'summary.json')):
        return ['[train] 已完成 (找到 summary.json), 跳过']
    os.makedirs(sdir, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if dev == 'cuda':
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
    data = T.Packed(PACKED, 'L2')
    sa = run_args('ours_x1f_np', 'L3', steps)
    student = T.Runner(sa.model, sa.mode, sa.res, dev, sa.geo, sa.prior)      # 先建学生, 初始化与对照一致
    teacher = load_net('ours_x1f_d16', 'L2', dev)
    lab_idx, n_keep, n_all = T.subset_train(data, 16)
    lab_set = set(int(i) for i in lab_idx)
    val_idx, occ_val = data.val_idx[:n_val], data.occ_val[:n_val]
    opt = torch.optim.Adam(student.net.parameters(), lr=sa.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    sampler = T.Sampler(data.train_idx, sa.batch, SEED)
    best_path, last_path = os.path.join(sdir, 'best.pth'), os.path.join(sdir, 'last.pth')
    step0, best, hist, train_sec = 0, {'mae': 1e9, 'step': -1}, [], 0.0
    if os.path.exists(last_path):
        ck = T.tload(last_path, dev)
        student.net.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        step0, best, hist, train_sec = ck['step'], ck['best'], ck['hist'], ck['train_sec']
        P(f'  从 last.pth 接着训, 已完成 {step0} 步')
    P(f'[train] 学生: 只用几何 ours, {steps} 步; 有四阶标签的训练图 {n_keep}/{n_all} 张 ({len(lab_idx)} 对), '
      f'其余 {len(data.train_idx) - len(lab_idx)} 对用精修标签')
    student.train()
    losses, t_seg = [], time.time()
    for step in range(step0, steps):
        idx = sampler.get(step)
        b = data.batch(idx, dev)
        labeled = torch.tensor([int(i) in lab_set for i in idx], device=dev)
        y = hybrid_labels(teacher, b, labeled)
        loss = T.masked_loss(student.forward(b), y, b['street'], sa.lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        losses.append(float(loss.item()))
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            train_sec += time.time() - t_seg
            sm = T.summarize(*T.evaluate(student, data, val_idx, occ_val, dev))
            rec = {'step': step + 1, 'loss': float(np.mean(losses[-eval_every:])), 'val_mae': sm['mae'][3],
                   'val_mae_o2': sm['mae'][2], 'train_min': train_sec / 60.0}
            hist.append(rec)
            flag = ''
            if rec['val_mae'] < best['mae']:
                best = {'mae': rec['val_mae'], 'step': step + 1}
                torch.save(student.net.state_dict(), best_path)
                flag = '  <- best'
            P(f"  step {step + 1:6d}/{steps}  loss {rec['loss']:.5f}  val MAE {rec['val_mae']:.3f} "
              f"(o>=2 {rec['val_mae_o2']:.2f})  已训练 {train_sec / 60:.1f} 分{flag}")
            torch.save({'model': student.net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'step': step + 1, 'best': best, 'hist': hist, 'train_sec': train_sec}, last_path)
            student.train()
            t_seg = time.time()
    summary = {'steps': steps, 'best_step': best['step'], 'val_best_mae': best['mae'], 'train_min': train_sec / 60.0,
               'n_labeled_maps': int(n_keep), 'n_labeled_pairs': int(len(lab_idx)),
               'n_pseudo_pairs': int(len(data.train_idx) - len(lab_idx)), 'teacher': 'L2_ours_x1f_d16 seed 0',
               'hist': hist}
    with open(os.path.join(sdir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    with open(os.path.join(sdir, 'curve.csv'), 'w', encoding='utf-8') as f:
        f.write('step,loss,val_mae,val_mae_o2,train_min\n')
        for h in hist:
            f.write(f"{h['step']},{h['loss']:.6g},{h['val_mae']:.6g},{h['val_mae_o2']:.6g},{h['train_min']:.4g}\n")
    return [f"[train] 完成: 训练 {train_sec / 60:.1f} 分, 最优步 {best['step']}, 验证 MAE {best['mae']:.3f} dB"]


# ============================================================================ eval
def test_metrics(runner, data, idx, occ, dev, bs=8):
    """逐对指标 (同 eval_final2.pair_metrics), 另加各层 |误差| <= 一个灰度级的像素数 G"""
    parts, G = [], np.zeros((len(idx), 4))
    for s in range(0, len(idx), bs):
        e = min(s + bs, len(idx))
        b = data.batch(idx[s:e], dev)
        with torch.no_grad():
            pred = runner.predict(b).clamp(0, 1)[:, 0].float().cpu().numpy()
        hi, lo = b['hi'][:, 0].cpu().numpy(), b['lo'][:, 0].cpu().numpy()
        street, oc = b['street'][:, 0].cpu().numpy(), np.array(occ[s:e])
        parts.append(E2.pair_metrics(pred, hi, lo, street, oc))
        err = np.abs(pred.astype(np.float64) - hi.astype(np.float64))
        for k in range(4):
            m = street if k == 3 else (street & (oc == k))
            G[s:e, k] = ((err <= GRAY + 1e-6) & m).reshape(e - s, -1).sum(1)
    M = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    M['G'] = G
    return M


def label_quality(teacher, data, idx, dev, bs=8):
    """精修标签相对真 IRT4HR 的街道 MAE (dB), 在没有四阶标签的训练对上抽样"""
    S, C = 0.0, 0.0
    for s in range(0, len(idx), bs):
        b = data.batch(idx[s:s + bs], dev)
        with torch.no_grad():
            ref = torch.round(teacher.predict(b).clamp(0, 1) * 255.0) / 255.0
        st = b['street']
        S += float(((ref - b['hi']).abs() * st).sum())
        C += float(st.sum())
    return S / max(C, 1) * T.DB


def describe(name, M):
    sm = E2.summ(M)
    c = np.maximum(M['C'].sum(0), 1)
    g = 100 * M['G'].sum(0) / c
    cov = sm['cov']['-127']
    return (f"   {name:<36} MAE o0/o1/o2/全部 {sm['mae'][0]:.3f} {sm['mae'][1]:.3f} {sm['mae'][2]:.3f} {sm['mae'][3]:.3f}"
            f"  RMSE {sm['rmse'][3]:.3f}  >3/6/10dB {sm['tail']['3dB'][3]:.2f} {sm['tail']['6dB'][3]:.2f} "
            f"{sm['tail']['10dB'][3]:.2f}%  一个灰度级内 全部 {g[3]:.2f}% o>=2 {g[2]:.2f}%"
            f"  覆盖(-127) 错判 {cov['pred_wrong_%']:.2f}% 漏判 {cov['pred_miss_%']:.2f}% 误报 {cov['pred_false_%']:.2f}%")


def paired(Ma, Mb, maps, label):
    ua, va = E2.per_map(Ma, maps, 3)
    ub, vb = E2.per_map(Mb, maps, 3)
    d = va - vb
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = float('nan')
    if importlib.util.find_spec('scipy') and d.size > 5:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d).pvalue)
    return (f"   {label}: 逐图 MAE 差均值 {d.mean():+.3f} dB [{lo:+.3f}, {hi:+.3f}], Wilcoxon p = {p:.3g}, "
            f"前者更好的图 {int((d < 0).sum())}/{d.size}")


def stage_eval(out, dev, n_test):
    sdir = os.path.join(out, 'student_pseudo16')
    if not os.path.exists(os.path.join(sdir, 'best.pth')):
        raise Exception(f'没有学生检查点 {sdir}\\best.pth, 先跑 train')
    data = T.Packed(PACKED, 'L2')
    idx, occ = data.test_idx[:n_test], data.occ_test[:n_test]
    maps = np.asarray(data.pairs[idx, 0])
    sa = run_args('ours_x1f_np', 'L3', STEPS)
    student = T.Runner(sa.model, sa.mode, sa.res, dev, sa.geo, sa.prior)
    student.net.load_state_dict(T.tload(os.path.join(sdir, 'best.pth'), dev))
    student.eval()
    teacher = load_net('ours_x1f_d16', 'L2', dev)
    entries = [('IRT2HR (cheap tier)', T.SimpleRunner('identity')),
               ('refiner, full labels (ours_x1f)', load_net('ours_x1f', 'L2', dev)),
               ('refiner, 1/16 labels (teacher)', teacher),
               ('geometry-only, IRT4 labels (control)', load_net('ours_x1f_np', 'L3', dev)),
               ('geometry-only, hybrid labels (student)', student)]
    Ms, lines = {}, [f'[eval] 测试集 {len(idx)} 对, 目标一律为真 IRT4HR']
    for name, r in entries:
        t0 = time.time()
        Ms[name] = test_metrics(r, data, idx, occ, dev)
        lines.append(describe(name, Ms[name]))
        P(lines[-1], f'  ({time.time() - t0:.0f} s)')
    lines.append(paired(Ms['geometry-only, hybrid labels (student)'], Ms['geometry-only, IRT4 labels (control)'],
                        maps, '学生 - 对照'))
    lab_idx, _, _ = T.subset_train(data, 16)
    rest = np.setdiff1d(data.train_idx, lab_idx)[:1000]
    lines.append(f'   精修标签本身的质量: 抽 {len(rest)} 个没有四阶标签的训练对, 街道 MAE {label_quality(teacher, data, rest, dev):.3f} dB')
    return lines


# ============================================================================ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='hist,train,eval')
    ap.add_argument('--smoke', action='store_true', help='试跑: 50 步, 16 对验证, 16 对测试, 输出到 label_exp_smoke')
    a = ap.parse_args()
    T.add_code_dir(T.CODE_DIR)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = os.path.join(HERE, 'label_exp_smoke' if a.smoke else 'label_exp')
    os.makedirs(out, exist_ok=True)
    steps, every, n_val, n_test = (50, 50, 16, 16) if a.smoke else (STEPS, 1000, 10 ** 9, 10 ** 9)
    stages = ['hist', 'train', 'eval'] if a.smoke else [s.strip() for s in a.stages.split(',') if s.strip()]
    lines = ['=' * 100, f'label_exp  {time.strftime("%Y-%m-%d %H:%M")}  device={dev}  步骤 {stages}', '=' * 100]
    for s in stages:
        if s == 'hist':
            part = stage_hist()
        elif s == 'train':
            part = stage_train(out, dev, steps, every, n_val)
        elif s == 'eval':
            part = stage_eval(out, dev, n_test)
        else:
            raise Exception(f'未知步骤 {s}')
        lines += part
        P('\n'.join(part))
    rep = os.path.join(out, f'label_exp_report_{time.strftime("%Y%m%d_%H%M%S")}.txt')
    with open(rep, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    P(f'\n完成。报告: {rep}')


if __name__ == '__main__':
    main()
