"""
DataLoader构建（带诊断打印）。
"""
import torch
from torch.utils.data import WeightedRandomSampler
from datasets.dataset import (RetinalPatchDataset, get_train_transforms,
                              get_val_transforms)


DEBUG = True


def retinal_collate(batch):
    """
    自定义 collate_fn（带诊断）。
    """
    if DEBUG:
        # 检查 batch 内各字段形状
        shapes = {}
        for b in batch:
            for k, v in b.items():
                if isinstance(v, torch.Tensor):
                    shapes.setdefault(k, set()).add(tuple(v.shape))
        print(f"\n[retinal_collate] batch_size={len(batch)}")
        for k, sh in shapes.items():
            print(f"  {k}: shapes={sh}")
            if len(sh) > 1:
                print(f"    !!! 形状不一致 !!!")

    try:
        images = torch.stack(
            [b["image"].clone().detach().contiguous() for b in batch], dim=0
        )
        masks = torch.stack(
            [b["mask"].clone().detach().contiguous() for b in batch], dim=0
        )
        fovs = torch.stack(
            [b["fov"].clone().detach().contiguous() for b in batch], dim=0
        )
        dataset_ids = torch.tensor(
            [int(b["dataset_id"]) for b in batch], dtype=torch.long
        )
        dataset_names = [b["dataset_name"] for b in batch]

        if DEBUG:
            print(f"  collate 成功: image={tuple(images.shape)}, "
                  f"mask={tuple(masks.shape)}, fov={tuple(fovs.shape)}")

        return {
            "image": images,
            "mask": masks,
            "fov": fovs,
            "dataset_id": dataset_ids,
            "dataset_name": dataset_names,
        }
    except Exception as e:
        print(f"\n!!! retinal_collate 出错 !!!")
        print(f"  错误: {type(e).__name__}: {e}")
        for i, b in enumerate(batch):
            print(f"  样本 {i}:")
            for k, v in b.items():
                if isinstance(v, torch.Tensor):
                    print(f"    {k}: shape={tuple(v.shape)}, dtype={v.dtype}")
                else:
                    print(f"    {k}: {v}")
        import traceback
        traceback.print_exc()
        raise


def build_sampler(dataset):
    counts = {}
    for s in dataset.samples:
        counts[s["dataset"]] = counts.get(s["dataset"], 0) + 1
    total = sum(counts.values())
    n_ds = max(len([c for c in counts.values() if c > 0]), 1)
    target = total / n_ds
    weights = [target / max(counts[s["dataset"]], 1)
               for s in dataset.samples]
    return WeightedRandomSampler(
        torch.DoubleTensor(weights), num_samples=total, replacement=True
    )