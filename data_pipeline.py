"""
RadioMapSeer 数据管线 —— 三分版 (train/val/test 按地图互斥切分)
  相对原 data_pipeline.py 只改了 split 逻辑: 'train'/'val'/'test' 三选一
  旧代码里 split='val' 的调用不用改, 但语义变了 (见下方说明), 训练脚本已同步调整

划分方式: 700 张地图排序后
  test  = 最后 70 张 (631-700)  <- 整个流程只在最后跑一次, 中途不看
  val   = 倒数 71-140 张 (561-630) <- 训练中监控/选 lam/早停用这个
  train = 其余 560 张 (0-560)

用法不变: RadioMapSeerFidelity(scale=4, split='train'/'val'/'test')
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image

ROOT = r"D:\paper1\RadioMapSeer"
N_VAL = 70
N_TEST = 70


class RadioMapSeerFidelity(Dataset):
    def __init__(self, root=ROOT, scale=4, size=256, split='train',
                 val_maps=N_VAL, test_maps=N_TEST, source_tier='IRT2'):
        self.scale, self.size = scale, size
        self.tgt_dir = os.path.join(root, 'gain', 'IRT4')
        self.src_dir = os.path.join(root, 'gain', source_tier)
        self.bld_dir = os.path.join(root, 'png', 'buildings_complete')
        self.ant_dir = os.path.join(root, 'png', 'antennas')

        pairs = []
        for fn in os.listdir(self.tgt_dir):
            if fn.endswith('.png'):
                m, t = fn[:-4].split('_'); pairs.append((int(m), int(t)))
        pairs.sort()
        maps = sorted(set(m for m, _ in pairs))

        n = len(maps)
        test_set = set(maps[n - test_maps:])
        val_set = set(maps[n - test_maps - val_maps: n - test_maps])
        train_set = set(maps[: n - test_maps - val_maps])

        if split == 'train':
            keep = lambda m: m in train_set
        elif split == 'val':
            keep = lambda m: m in val_set
        elif split == 'test':
            keep = lambda m: m in test_set
        else:
            raise ValueError(f"split 必须是 'train'/'val'/'test', 收到: {split}")

        self.split = split
        self.pairs = [(m, t) for (m, t) in pairs if keep(m)]
        self._n_train_maps = len(train_set)
        self._n_val_maps = len(val_set)
        self._n_test_maps = len(test_set)

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _load(path):
        arr = np.asarray(Image.open(path).convert('L'), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)

    def _dist_map(self, ant_path):
        ant = np.asarray(Image.open(ant_path).convert('L'), dtype=np.float32)
        ty, tx = np.unravel_index(int(np.argmax(ant)), ant.shape)
        yy, xx = np.mgrid[0:self.size, 0:self.size]
        d = np.sqrt((yy - ty) ** 2 + (xx - tx) ** 2).astype(np.float32)
        d /= (self.size * np.sqrt(2.0))
        return torch.from_numpy(d).unsqueeze(0)

    def __getitem__(self, idx):
        m, t = self.pairs[idx]
        src  = self._load(os.path.join(self.src_dir, f'{m}_{t}.png'))
        tgt  = self._load(os.path.join(self.tgt_dir, f'{m}_{t}.png'))
        bld  = self._load(os.path.join(self.bld_dir, f'{m}.png'))
        dist = self._dist_map(os.path.join(self.ant_dir, f'{m}_{t}.png'))

        lr_size = self.size // self.scale
        lr = F.interpolate(src.unsqueeze(0), size=(lr_size, lr_size),
                           mode='area').squeeze(0)

        return {'coarse': lr, 'mask': bld, 'dist': dist,
                'target': tgt, 'src_hr': src, 'id': f'{m}_{t}'}


if __name__ == '__main__':
    tr = RadioMapSeerFidelity(scale=4, split='train')
    va = RadioMapSeerFidelity(scale=4, split='val')
    te = RadioMapSeerFidelity(scale=4, split='test')
    print(f"train: {len(tr)} 对 ({tr._n_train_maps} 张地图)")
    print(f"val  : {len(va)} 对 ({va._n_val_maps} 张地图)  <- 训练中监控/选lam/早停")
    print(f"test : {len(te)} 对 ({te._n_test_maps} 张地图)  <- 只在最后跑一次")
    tr_maps = set(m for m, t in tr.pairs)
    va_maps = set(m for m, t in va.pairs)
    te_maps = set(m for m, t in te.pairs)
    assert not (tr_maps & va_maps), "train/val 地图有重叠!"
    assert not (tr_maps & te_maps), "train/test 地图有重叠!"
    assert not (va_maps & te_maps), "val/test 地图有重叠!"
    print("三份互斥性检查通过, 无重叠地图")
