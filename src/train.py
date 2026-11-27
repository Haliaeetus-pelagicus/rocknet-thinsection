"""Train the multi-task thin-section model. Stage commands are in configs/."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from .constraints import (
    apply_mineral_lith_prior,
    apply_pair_rerank,
    arcface_logits,
    build_group_lith_mask,
    build_informal_lith_aliases,
    build_lith_mineral_prior,
    constrain_lith_logits,
    cosine_class_logits,
    decode_group_and_lith,
    dump_constraints,
    informal_from_slide,
    normalize_lith_name,
    unique_pair_index,
)
from .dataset import ThinSectionDataset
from .model import RockNet

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs"


def mineral_pos_weight(ds: ThinSectionDataset) -> torch.Tensor:
    mats = []
    for ms in ds.df["minerals"].fillna(""):
        vec = np.zeros(ds.n_minerals, dtype=np.float32)
        for name in str(ms).split("|"):
            idx = ds.mineral_to_idx.get(name)
            if idx is not None:
                vec[idx] = 1.0
        mats.append(vec)
    mat = np.stack(mats, axis=0)
    pos = mat.sum(axis=0)
    neg = len(mat) - pos
    w = neg / np.clip(pos, 1.0, None)
    return torch.tensor(np.clip(w, 1.0, 20.0), dtype=torch.float32)


def lithology_weight(ds: ThinSectionDataset, n_classes: int) -> torch.Tensor:
    counts = np.bincount(ds.df["lithology_id"].to_numpy(), minlength=n_classes).astype(np.float32)
    w = 1.0 / np.sqrt(np.clip(counts, 1.0, None))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    mineral_thr: float = 0.45,
    group_lith_mask=None,
    sed_group_id: int | None = None,
    ign_group_id: int | None = None,
    meta_group_id: int | None = None,
    mineral_prior=None,
    lambda_mlith_decode: float = 0.0,
    use_arcface: bool = False,
    arcface_s: float = 16.0,
    pair_index: list[tuple[int, int]] | None = None,
    pair_rerank_gap: float = 0.0,
):
    model.eval()
    lith_correct = 0
    lith_top3 = 0
    group_correct = 0
    sed_correct = 0
    sed_n = 0
    ign_correct = 0
    ign_n = 0
    meta_correct = 0
    meta_n = 0
    n = 0
    y_true, y_pred = [], []
    content_mae = 0.0
    pix_acc = 0.0
    n_mask = 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        lith = batch["lithology"].to(device)
        group = batch["group"].to(device)
        minerals = batch["minerals"].to(device)
        contents = batch["contents"].to(device)
        mask = batch["mask"].to(device)
        out = model(x)
        lith_logits = out["lithology"]
        if use_arcface:
            lith_logits = cosine_class_logits(out["feat"], model.lithology_head.weight, scale=arcface_s)
        if group_lith_mask is not None:
            pred_group, lith_prob, _ = decode_group_and_lith(out["group"], lith_logits, group_lith_mask)
            if mineral_prior is not None and lambda_mlith_decode > 0:
                lith_prob = apply_mineral_lith_prior(lith_prob, out["minerals"], mineral_prior, lambda_mlith_decode)
            if pair_rerank_gap > 0 and "pair" in out:
                lith_prob = apply_pair_rerank(lith_prob, out["pair"], pair_index or [], max_gap=pair_rerank_gap)
            pred_lith = lith_prob.argmax(dim=1)
            top3 = lith_prob.topk(3, dim=1).indices
        else:
            pred_lith = lith_logits.argmax(dim=1)
            top3 = lith_logits.topk(3, dim=1).indices
            pred_group = out["group"].argmax(dim=1)
        pred_min = (out["minerals"].sigmoid() >= mineral_thr).float()
        lith_ok = pred_lith == lith
        lith_correct += lith_ok.sum().item()
        lith_top3 += (top3 == lith.unsqueeze(1)).any(dim=1).sum().item()
        group_correct += (pred_group == group).sum().item()
        if sed_group_id is not None:
            sed_m = group == sed_group_id
            sed_correct += (lith_ok & sed_m).sum().item()
            sed_n += sed_m.sum().item()
        if ign_group_id is not None:
            ign_m = group == ign_group_id
            ign_correct += (lith_ok & ign_m).sum().item()
            ign_n += ign_m.sum().item()
        if meta_group_id is not None:
            meta_m = group == meta_group_id
            meta_correct += (lith_ok & meta_m).sum().item()
            meta_n += meta_m.sum().item()
        n += lith.size(0)
        y_true.append(minerals.cpu().numpy())
        y_pred.append(pred_min.cpu().numpy())
        if "seg" in out:
            pred_frac = out["seg"].softmax(dim=1).mean(dim=(2, 3))
            content_mae += (pred_frac - contents).abs().mean(dim=1).sum().item()
            pix_acc += (out["seg"].argmax(dim=1) == mask).float().mean(dim=(1, 2)).sum().item()
            n_mask += lith.size(0)
    yt = np.concatenate(y_true, axis=0)
    yp = np.concatenate(y_pred, axis=0)
    tp = (yt * yp).sum(axis=0)
    fp = ((1 - yt) * yp).sum(axis=0)
    fn = (yt * (1 - yp)).sum(axis=0)
    prec = tp / np.clip(tp + fp, 1e-8, None)
    rec = tp / np.clip(tp + fn, 1e-8, None)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-8, None)
    support = yt.sum(axis=0) > 0
    macro_f1 = float(f1[support].mean()) if support.any() else 0.0
    micro_p = tp.sum() / np.clip(tp.sum() + fp.sum(), 1e-8, None)
    micro_r = tp.sum() / np.clip(tp.sum() + fn.sum(), 1e-8, None)
    micro_f1 = float(2 * micro_p * micro_r / np.clip(micro_p + micro_r, 1e-8, None))
    return {
        "lithology_acc": lith_correct / n,
        "lithology_top3": lith_top3 / n,
        "group_acc": group_correct / n,
        "sed_lithology_acc": (sed_correct / sed_n) if sed_n else 0.0,
        "sed_n": sed_n,
        "ign_lithology_acc": (ign_correct / ign_n) if ign_n else 0.0,
        "ign_n": ign_n,
        "meta_lithology_acc": (meta_correct / meta_n) if meta_n else 0.0,
        "meta_n": meta_n,
        "mineral_macro_f1": macro_f1,
        "mineral_micro_f1": micro_f1,
        "content_mae": content_mae / max(n_mask, 1),
        "mask_pixel_acc": pix_acc / max(n_mask, 1),
        "n": n,
    }


def make_lith_sampler(
    ds: ThinSectionDataset,
    n_classes: int,
    focus_ids: set[int] | None = None,
    meta_group_id: int | None = None,
    focus_boost: float = 3.6,
    meta_boost: float = 1.25,
    extra_group_id: int | None = None,
    extra_boost: float = 1.0,
    group_boosts: dict[int, float] | None = None,
) -> WeightedRandomSampler:
    ids = ds.df["lithology_id"].to_numpy()
    counts = np.bincount(ids, minlength=n_classes).astype(np.float64)
    class_w = 1.0 / np.sqrt(np.clip(counts, 1.0, None))
    if focus_ids:
        for i in focus_ids:
            if 0 <= i < len(class_w):
                class_w[i] *= focus_boost
    sample_w = class_w[ids]
    if "group_id" in ds.df.columns:
        groups = ds.df["group_id"].to_numpy()
        if meta_group_id is not None:
            sample_w = np.where(groups == meta_group_id, sample_w * meta_boost, sample_w)
        if extra_group_id is not None and extra_boost > 1.0:
            sample_w = np.where(groups == extra_group_id, sample_w * extra_boost, sample_w)
        if group_boosts:
            for gid, boost in group_boosts.items():
                if boost > 1.0:
                    sample_w = np.where(groups == gid, sample_w * boost, sample_w)
    return WeightedRandomSampler(torch.tensor(sample_w, dtype=torch.double), num_samples=len(sample_w), replacement=True)


def topk_margin_loss(logits: torch.Tensor, target: torch.Tensor, k: int = 3, margin: float = 0.15) -> torch.Tensor:
    """真类 logit 应不低于第 k 名，把真类推进 Top3。"""
    true = logits.gather(1, target.unsqueeze(1)).squeeze(1)
    kth = logits.topk(k, dim=1).values[:, -1]
    return torch.relu(kth - true + margin).mean()


def top1_margin_loss(logits: torch.Tensor, target: torch.Tensor, margin: float = 0.25) -> torch.Tensor:
    """真类应高于第二名，直接抬升岩性 Top-1。"""
    true = logits.gather(1, target.unsqueeze(1)).squeeze(1)
    logits2 = logits.clone()
    logits2.scatter_(1, target.unsqueeze(1), float("-inf"))
    runner = logits2.max(dim=1).values
    return torch.relu(runner - true + margin).mean()


def pairwise_margin_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pair_index: list[tuple[int, int]],
    margin: float = 0.45,
) -> torch.Tensor:
    """易混岩性对：真类 logit 应明显高于成对混淆类。"""
    if not pair_index:
        return logits.new_zeros(())
    losses = []
    for i, j in pair_index:
        mask = target == i
        if not bool(mask.any()):
            continue
        losses.append(torch.relu(logits[mask, j] - logits[mask, i] + margin).mean())
    if not losses:
        return logits.new_zeros(())
    return torch.stack(losses).mean()


def mineral_lith_consistency_loss(
    lith_logits: torch.Tensor,
    mineral_logits: torch.Tensor,
    prior: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """信息表岩性–矿物先验：真类应由当前矿物组合给出较高支持。"""
    min_p = mineral_logits.sigmoid()
    implied = (min_p @ prior.transpose(0, 1)).clamp_min(1e-8)
    implied = implied / implied.sum(dim=1, keepdim=True)
    return -implied.gather(1, target.unsqueeze(1)).log().mean()


def rebalance_rare_splits(df, min_train_slides: int = 1):
    """把完全没进训练集的岩性（如伟晶岩、假白榴石响岩）抽一部分薄片改入 train。"""
    df = df.copy()
    for lith, g in df.groupby("lithology"):
        train_slides = g.loc[g["split"] == "train", "slide"].drop_duplicates()
        if len(train_slides) >= min_train_slides:
            continue
        slides = sorted(g["slide"].drop_duplicates().tolist())
        n_move = max(1, int(round(len(slides) * 0.7)))
        df.loc[df["slide"].isin(slides[:n_move]), "split"] = "train"
    return df


def maximize_train_split(df, val_frac: float = 0.10, seed: int = 42):
    """几乎全部图像进 train；每类按图像数留 val_frac 做内部选轮，允许同薄片跨划分。"""
    df = df.copy()
    rng = np.random.RandomState(seed)
    df["split"] = "train"
    for _, g in df.groupby("lithology"):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        if len(idx) < 10:
            continue
        n_val = max(1, int(round(len(idx) * val_frac)))
        n_val = min(n_val, len(idx) // 5)
        df.loc[idx[:n_val], "split"] = "val"
    return df


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if torch.is_floating_point(v):
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def pair_expert_loss(pair_logits: torch.Tensor, target: torch.Tensor, pair_index: list[tuple[int, int]]) -> torch.Tensor:
    if pair_logits is None or not pair_index:
        return torch.zeros((), device=target.device, dtype=torch.float32)
    losses = []
    for k, (i, j) in enumerate(pair_index):
        if k >= pair_logits.size(1):
            break
        mask = (target == i) | (target == j)
        if not bool(mask.any()):
            continue
        label = (target[mask] == i).float()
        losses.append(F.binary_cross_entropy_with_logits(pair_logits[mask, k].float(), label))
    if not losses:
        return pair_logits.new_zeros(())
    return torch.stack(losses).mean()


HARD_FOCUS_LITHOLOGIES = [
    "石英二长岩",
    "花岗岩",
    "黑云母花岗岩",
    "花岗闪长岩",
    "石英闪长岩",
    "苏长辉长岩",
    "方解石碳酸岩",
    "伟晶岩",
    "花岗斑岩",
    "燧石",
    "沉积石英岩",
    "英安质熔结凝灰岩",
    "英安质晶屑玻屑熔结凝灰岩",
    "凝灰质粉砂岩",
    "方柱石矽卡岩",
    "透闪石大理岩",
    "透辉石大理岩",
]

META_FOCUS_LITHOLOGIES = [
    "矽线石片麻岩",
    "矽线石钾长片麻岩",
    "石榴二云母片岩",
    "二云母片岩",
    "十字石片岩",
    "石榴十字石片岩",
    "方柱石矽卡岩",
    "透闪石大理岩",
    "麻粒岩",
    "矽线石二云母片岩",
    "石榴黑云钾长片麻岩",
    "矽线石榴黑云钾长片麻岩",
    "混合岩化黑云母斜长片麻岩",
]


def align_informal_lithology(df: pd.DataFrame, lithology_classes: list[str], groups: set[str] | None = None) -> pd.DataFrame:
    """薄片俗名本身也是正式类时，把信息表细名改回俗名，与验证集文件名对齐。"""
    df = df.copy()
    name_to_id = {n: i for i, n in enumerate(lithology_classes)}
    class_set = set(lithology_classes)
    n_changed = 0
    for i, row in df.iterrows():
        if groups and str(row["group"]) not in groups:
            continue
        inf = informal_from_slide(row["slide"])
        cur = normalize_lith_name(str(row["lithology"]))
        if inf in class_set and inf != cur:
            df.at[i, "lithology"] = inf
            df.at[i, "lithology_id"] = int(name_to_id[inf])
            n_changed += 1
    print(f"align-informal: remapped {n_changed} tiles", list(groups) if groups else "all")
    return df


def zero_frozen_class_grads(model, keep_lith: torch.Tensor | None, keep_pairs: torch.Tensor | None):
    if keep_lith is not None and model.lithology_head.weight.grad is not None:
        model.lithology_head.weight.grad[~keep_lith] = 0
        if model.lithology_head.bias is not None and model.lithology_head.bias.grad is not None:
            model.lithology_head.bias.grad[~keep_lith] = 0
    pair_head = getattr(model, "pair_head", None)
    if keep_pairs is not None and pair_head is not None and pair_head.weight.grad is not None:
        model.pair_head.weight.grad[~keep_pairs] = 0
        if model.pair_head.bias is not None and model.pair_head.bias.grad is not None:
            model.pair_head.bias.grad[~keep_pairs] = 0


FOCUS_LITHOLOGIES = [
    "伟晶岩",
    "假白榴石响岩",
    "硅质岩",
    "石英岩屑砂岩",
    "石英岩屑杂砂岩",
    "纯石英砂岩",
    "石英长石砂岩",
    "黑云角闪斜长片麻岩",
    "混合岩化黑云母斜长片麻岩",
    "矽线石片麻岩",
    "矽线石钾长片麻岩",
    "透辉石大理岩",
    "变粒岩",
    "变质流纹岩",
    "角页岩",
    "片麻状混合岩",
    "方柱石矽卡岩",
    "电气石千枚岩",
    "黝帘石阳起石片岩",
    "矽线石榴黑云钾长片麻岩",
    "蓝晶黑云钾长片麻岩",
    "石榴蓝晶黑云钾长片麻岩",
    "石榴二云母片岩",
    "二云母片岩",
    "流纹岩",
    "珍珠岩",
    "碎裂花岗岩",
    "花岗闪长岩",
    "石英闪长岩",
    "亮晶砂屑石灰岩",
    "亮晶团块球粒石灰岩",
    "花岗岩",
    "黑云母花岗岩",
    "页岩",
    "铝土矿",
    "斑脱岩",
    "亮晶海百合屑石灰岩",
    "长石石英砂岩",
    "残余砂屑细晶白云岩",
    "流纹质熔结角砾凝灰岩",
    "英安质熔结凝灰岩",
    "英安岩",
    "英安质晶屑玻屑熔结凝灰岩",
    "沉凝灰岩",
    "十字石片岩",
    "蓝闪石片岩",
    "红柱石角岩",
    "含生物屑微晶石灰岩",
    "硬砂岩",
    "流纹质熔结角砾凝灰岩",
    "花岗闪长岩",
    "流纹岩",
    "辉绿岩",
    "正长岩",
    "粗安岩",
    "纯橄岩",
    "斜长岩",
    "霞石正长岩",
    "细碧岩",
    "珍珠岩",
    "花岗斑岩",
    "黝方石响岩",
    "橄榄粒玄岩",
    "辉石二长斑岩",
    "方解石碳酸岩",
    "矽线石片麻岩",
    "透辉石大理岩",
    "变粒岩",
    "石榴二云母片岩",
    "角页岩",
    "变质流纹岩",
    "片麻状混合岩",
    "混合岩化黑云角闪斜长片麻岩",
    "石榴黑云钾长片麻岩",
    "电气石千枚岩",
]

CONFUSION_PAIRS = [
    ("矽线石片麻岩", "矽线石钾长片麻岩"),
    ("矽线石钾长片麻岩", "矽线石片麻岩"),
    ("石榴二云母片岩", "二云母片岩"),
    ("二云母片岩", "石榴二云母片岩"),
    ("亮晶砂屑石灰岩", "亮晶团块球粒石灰岩"),
    ("亮晶团块球粒石灰岩", "亮晶砂屑石灰岩"),
    ("花岗闪长岩", "石英闪长岩"),
    ("石英闪长岩", "花岗闪长岩"),
    ("流纹岩", "珍珠岩"),
    ("流纹岩", "碎裂花岗岩"),
    ("珍珠岩", "流纹岩"),
    ("石英岩屑杂砂岩", "页岩"),
    ("页岩", "石英岩屑杂砂岩"),
    ("页岩", "铝土矿"),
    ("铝土矿", "页岩"),
    ("铝土矿", "钛辉石岩"),
    ("亮晶砂屑石灰岩", "含生物屑微晶石灰岩"),
    ("沉凝灰岩", "英安质熔结凝灰岩"),
    ("英安质晶屑玻屑熔结凝灰岩", "英安质熔结凝灰岩"),
    ("含生物屑微晶石灰岩", "亮晶团块球粒石灰岩"),
    ("含生物屑微晶石灰岩", "亮晶砂屑石灰岩"),
    ("流纹质熔结角砾凝灰岩", "碎裂花岗岩"),
    ("流纹质熔结角砾凝灰岩", "英安质熔结凝灰岩"),
    ("橄榄粒玄岩", "橄榄玄武岩"),
    ("辉绿岩", "霞石正长岩"),
    ("斜长岩", "花岗岩"),
    ("霞石正长岩", "伟晶岩"),
    ("珍珠岩", "流纹质熔结角砾凝灰岩"),
    ("花岗闪长岩", "伟晶岩"),
    ("花岗斑岩", "花岗闪长岩"),
    ("花岗岩", "伟晶岩"),
    ("黑云母花岗岩", "石英二长岩"),
    ("黝方石响岩", "蛇纹岩"),
    ("细碧岩", "黝方石响岩"),
    ("假白榴石响岩", "蛇纹岩"),
    ("苏长辉长岩", "二辉橄榄岩"),
    ("纯橄岩", "辉石橄榄岩"),
    ("辉石二长斑岩", "石英闪长岩"),
    ("十字石片岩", "石榴十字石片岩"),
    ("蓝闪石片岩", "二云母片岩"),
    ("角页岩", "蓝晶黑云钾长片麻岩"),
    ("变质流纹岩", "十字石片岩"),
    ("变质流纹岩", "碎裂花岗岩"),
    ("片麻状混合岩", "石榴二云母片岩"),
    ("混合岩化黑云角闪斜长片麻岩", "片麻状混合岩"),
    ("石榴黑云钾长片麻岩", "黑云角闪斜长片麻岩"),
    ("电气石千枚岩", "十字石片岩"),
    ("变粒岩", "混合岩化黑云母斜长片麻岩"),
    ("变粒岩", "混合岩化黑云母斜长片麻岩"),
    ("花岗岩", "黑云母花岗岩"),
    ("黑云母花岗岩", "花岗岩"),
    ("透辉石大理岩", "透闪石大理岩"),
    ("透辉石大理岩", "蓝闪石片岩"),
    ("角页岩", "石英岩屑杂砂岩"),
    ("石英岩屑砂岩", "纯石英砂岩"),
    ("硬砂岩", "页岩"),
    ("硬砂岩", "石英岩屑杂砂岩"),
    ("页岩", "硬砂岩"),
    ("亮晶砂屑石灰岩", "亮晶海百合屑石灰岩"),
    ("花岗闪长岩", "花岗岩"),
    ("花岗闪长岩", "黑云母花岗岩"),
    ("变质流纹岩", "流纹岩"),
    ("变粒岩", "角页岩"),
    ("矽线石片麻岩", "矽线石榴黑云钾长片麻岩"),
]

EXTRA_MARGIN_PAIRS = [
    ("石英二长岩", "黑云母花岗岩"),
    ("花岗岩", "石英二长岩"),
    ("石英二长岩", "花岗闪长岩"),
    ("燧石", "凝灰质粉砂岩"),
    ("英安质熔结凝灰岩", "英安质晶屑玻屑熔结凝灰岩"),
    ("苏长辉长岩", "斜长岩"),
    ("方解石碳酸岩", "橄榄粒玄岩"),
    ("方柱石矽卡岩", "钛辉石岩"),
    ("透闪石大理岩", "钙质粉砂岩"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lambda-mineral", type=float, default=1.0)
    parser.add_argument("--lambda-group", type=float, default=0.3)
    parser.add_argument("--lambda-seg", type=float, default=0.8)
    parser.add_argument("--lambda-content", type=float, default=0.6)
    parser.add_argument("--lambda-hier", type=float, default=0.45, help="信息表大类-岩性层次约束")
    parser.add_argument("--lambda-top3", type=float, default=0.0, help="岩性 Top3 间隔损失")
    parser.add_argument("--lambda-top1", type=float, default=0.0, help="岩性 Top1 间隔损失")
    parser.add_argument("--lambda-pair", type=float, default=0.0, help="易混岩性成对间隔损失")
    parser.add_argument("--lambda-gcons", type=float, default=0.0, help="岩性预测与大类一致的约束")
    parser.add_argument("--meta-group-w", type=float, default=1.0, help="变质岩大类损失倍率")
    parser.add_argument("--meta-sample-boost", type=float, default=1.25, help="变质岩采样倍率")
    parser.add_argument("--sed-group-w", type=float, default=1.0, help="沉积岩大类损失倍率")
    parser.add_argument("--sed-lith-w", type=float, default=1.0, help="沉积岩岩性损失倍率")
    parser.add_argument("--sed-sample-boost", type=float, default=1.0, help="沉积岩采样倍率")
    parser.add_argument("--sed-ckpt-w", type=float, default=0.0, help="检查点分数中内部验证沉积岩岩性权重")
    parser.add_argument("--lambda-mlith", type=float, default=0.0, help="岩性-矿物先验一致性损失")
    parser.add_argument("--lambda-mlith-decode", type=float, default=0.0, help="推理时矿物先验校正强度")
    parser.add_argument("--pair-margin", type=float, default=0.45, help="成对间隔损失的间隔")
    parser.add_argument("--top1-margin", type=float, default=0.25, help="Top1 间隔")
    parser.add_argument("--focal-gamma", type=float, default=0.0, help="岩性 focal loss 的 gamma，0 表示不用")
    parser.add_argument("--ign-lith-w", type=float, default=1.0, help="火成岩岩性损失倍率")
    parser.add_argument("--meta-lith-w", type=float, default=1.0, help="变质岩岩性损失倍率")
    parser.add_argument("--ign-sample-boost", type=float, default=1.0, help="火成岩采样倍率")
    parser.add_argument("--backbone-lr-mult", type=float, default=0.4, help="骨干学习率相对分类头的倍率")
    parser.add_argument("--label-smoothing", type=float, default=0.07)
    parser.add_argument("--focus-boost", type=float, default=3.6, help="难例岩性采样倍率")
    parser.add_argument("--out-dir", type=Path, default=None, help="模型和指标输出目录，默认 训练集/outputs")
    parser.add_argument("--resume", type=Path, default=None, help="热启动权重，默认原 outputs/checkpoints/best.pt")
    parser.add_argument("--balanced", action="store_true", help="按岩性逆频率加权采样")
    parser.add_argument("--rebalance-rare", action="store_true", help="把从未进入训练集的岩性薄片改入 train")
    parser.add_argument("--focus-hard", action="store_true", help="对验证集易错岩性加权采样")
    parser.add_argument("--use-all-labeled", action="store_true", help="用几乎全部标注薄片训练，只留少量 val")
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--use-gem", action="store_true")
    parser.add_argument("--use-arcface", action="store_true")
    parser.add_argument("--arcface-s", type=float, default=16.0)
    parser.add_argument("--arcface-m", type=float, default=0.15)
    parser.add_argument("--mask-ce", action="store_true", help="训练时按真值大类屏蔽跨类岩性")
    parser.add_argument("--lambda-pair-head", type=float, default=0.0)
    parser.add_argument("--pair-rerank-gap", type=float, default=0.18)
    parser.add_argument("--seg-size", type=int, default=0, help="分割头输出边长，0 表示与输入相同")
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--use-checkpoint", action="store_true", help="骨干 layer3/4 梯度检查点，省显存")
    parser.add_argument("--protect-other", action="store_true", help="冻结骨干与非目标大类头，避免沉积岩/火成岩掉点")
    parser.add_argument("--protect-hard", action="store_true", help="冻结骨干，只更新难例岩性原型与相关成对头")
    parser.add_argument("--align-informal", action="store_true", help="变质岩薄片俗名与正式类不一致时改回俗名")
    parser.add_argument("--tune-group", type=str, default="", help="只训练该大类样本，如 变质岩；可逗号分隔多个大类")
    args = parser.parse_args()

    src_index = ROOT / "outputs" / "dataset_index.csv"
    if not src_index.exists():
        from .prepare_labels import main as prepare

        prepare()

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    index_df = pd.read_csv(src_index)
    maps_src = ROOT / "outputs" / "label_maps.json"
    with open(maps_src, encoding="utf-8") as f:
        lith_classes_all = json.load(f)["lithology_classes"]
    if args.rebalance_rare:
        index_df = rebalance_rare_splits(index_df)
    if args.use_all_labeled:
        index_df = maximize_train_split(index_df, val_frac=args.val_frac)
    tune_groups = {g.strip() for g in args.tune_group.split(",") if g.strip()}
    if args.align_informal:
        gset = tune_groups or {"变质岩"}
        index_df = align_informal_lithology(index_df, lith_classes_all, gset)
    if tune_groups:
        n_hold = int(((index_df["split"] == "train") & (~index_df["group"].isin(tune_groups))).sum())
        index_df.loc[(index_df["split"] == "train") & (~index_df["group"].isin(tune_groups)), "split"] = "unused"
        print(f"tune-group {sorted(tune_groups)}: held out {n_hold} non-target train tiles")
    index_path = out_dir / "dataset_index.csv"
    index_df.to_csv(index_path, index=False, encoding="utf-8-sig")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "out_dir:", out_dir)
    train_ds = ThinSectionDataset("train", args.image_size, index_path=index_path)
    val_ds = ThinSectionDataset("val", args.image_size, index_path=index_path)
    has_test = bool((index_df["split"] == "test").any())
    test_ds = ThinSectionDataset("test", args.image_size, index_path=index_path) if has_test else val_ds
    n_lith = len(train_ds.lithology_classes)
    n_min = train_ds.n_minerals
    n_group = len(train_ds.group_classes)

    maps = {
        "lithology_classes": train_ds.lithology_classes,
        "group_classes": train_ds.group_classes,
        "mineral_classes": train_ds.mineral_classes,
        "mineral_to_idx": train_ds.mineral_to_idx,
    }
    group_lith_mask = build_group_lith_mask(maps, src_index).to(device)
    aliases = build_informal_lith_aliases(src_index)
    dump_constraints(out_dir / "constraints.json", maps, group_lith_mask.cpu(), aliases)
    if maps_src.exists():
        (out_dir / "label_maps.json").write_bytes(maps_src.read_bytes())

    name_to_id = {n: i for i, n in enumerate(train_ds.lithology_classes)}
    if args.protect_hard:
        focus_names = HARD_FOCUS_LITHOLOGIES
    elif args.protect_other:
        focus_names = META_FOCUS_LITHOLOGIES if (not tune_groups or "变质岩" in tune_groups) else HARD_FOCUS_LITHOLOGIES
    else:
        focus_names = FOCUS_LITHOLOGIES
    focus_ids = {name_to_id[n] for n in focus_names if n in name_to_id} if args.focus_hard else set()
    meta_gid = train_ds.group_classes.index("变质岩") if "变质岩" in train_ds.group_classes else None
    sed_gid = train_ds.group_classes.index("沉积岩") if "沉积岩" in train_ds.group_classes else None
    ign_gid = train_ds.group_classes.index("火成岩") if "火成岩" in train_ds.group_classes else None
    group_boosts = {}
    if ign_gid is not None and args.ign_sample_boost > 1.0:
        group_boosts[ign_gid] = args.ign_sample_boost
    sampler = (
        make_lith_sampler(
            train_ds,
            n_lith,
            focus_ids=focus_ids,
            meta_group_id=meta_gid,
            focus_boost=args.focus_boost,
            meta_boost=args.meta_sample_boost,
            extra_group_id=sed_gid,
            extra_boost=args.sed_sample_boost,
            group_boosts=group_boosts,
        )
        if args.balanced
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    print("n_train", len(train_ds), "n_val", len(val_ds), "n_test", len(test_ds) if has_test else 0)

    pair_index_unique = unique_pair_index(CONFUSION_PAIRS, name_to_id)
    model = RockNet(
        n_lith,
        n_min,
        n_group,
        use_gem=args.use_gem,
        n_pairs=len(pair_index_unique),
        use_checkpoint=args.use_checkpoint,
    ).to(device)
    resume_path = args.resume
    if resume_path is None and (DEFAULT_OUT / "checkpoints" / "best.pt").exists():
        resume_path = DEFAULT_OUT / "checkpoints" / "best.pt"
    if resume_path and Path(resume_path).exists():
        old = torch.load(resume_path, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(old["model"], strict=False)
        print("warm-start from", Path(resume_path).name, "missing", len(missing), "unexpected", len(unexpected))
    keep_lith_mask = None
    keep_pair_mask = None
    protect_heads = bool(args.protect_other or args.protect_hard)
    if protect_heads:
        for n, p in model.named_parameters():
            if n.startswith(("backbone", "group_head", "mineral_head", "seg_head", "pool")):
                p.requires_grad = False
        model.backbone.eval()
        keep_ids: set[int] = set()
        if args.protect_hard:
            keep_ids = {name_to_id[n] for n in HARD_FOCUS_LITHOLOGIES if n in name_to_id}
        else:
            gids = []
            if tune_groups:
                for gname, gid in (("沉积岩", sed_gid), ("火成岩", ign_gid), ("变质岩", meta_gid)):
                    if gname in tune_groups and gid is not None:
                        gids.append(gid)
            elif meta_gid is not None:
                gids.append(meta_gid)
            for gid in gids:
                keep_ids.update(i for i, ok in enumerate(group_lith_mask[gid].tolist()) if ok)
        keep_lith_mask = torch.zeros(n_lith, dtype=torch.bool, device=device)
        if keep_ids:
            keep_lith_mask[list(keep_ids)] = True
        keep_pair_mask = torch.zeros(max(len(pair_index_unique), 1), dtype=torch.bool, device=device)
        for k, (i, j) in enumerate(pair_index_unique):
            if i in keep_ids or j in keep_ids:
                keep_pair_mask[k] = True
        print(
            "protect: freeze backbone/group/mineral/seg; "
            f"lith rows={int(keep_lith_mask.sum())} pairs={int(keep_pair_mask.sum())} hard={args.protect_hard}"
        )
    lith_w = lithology_weight(train_ds, n_lith)
    if focus_ids:
        for i in focus_ids:
            lith_w[i] *= 2.2 if args.protect_hard else (1.8 if args.protect_other else 1.35)
        lith_w = lith_w / lith_w.mean()
    if args.sed_lith_w > 1.0 and not protect_heads:
        for name in ("页岩", "铝土矿", "亮晶砂屑石灰岩", "斑脱岩", "石英岩屑杂砂岩", "沉凝灰岩", "长石石英砂岩"):
            if name in name_to_id:
                lith_w[name_to_id[name]] *= 1.4
        lith_w = lith_w / lith_w.mean()
    extra_w_names = HARD_FOCUS_LITHOLOGIES if args.protect_hard else (
        META_FOCUS_LITHOLOGIES if args.protect_other else (
        "硬砂岩",
        "流纹岩",
        "花岗闪长岩",
        "石英岩屑杂砂岩",
        "亮晶砂屑石灰岩",
        "矽线石片麻岩",
        "变粒岩",
        "石榴二云母片岩",
        "透辉石大理岩",
        "角页岩",
        "变质流纹岩",
        "珍珠岩",
        "假白榴石响岩",
        "辉绿岩",
        "片麻状混合岩",
        )
    )
    for name in extra_w_names:
        if name in name_to_id:
            lith_w[name_to_id[name]] *= 2.0 if args.protect_hard else (1.7 if args.protect_other else 1.5)
    lith_w = lith_w / lith_w.mean()
    lith_w = lith_w.to(device)
    pair_index = [
        (name_to_id[a], name_to_id[b])
        for a, b in (CONFUSION_PAIRS + EXTRA_MARGIN_PAIRS)
        if a in name_to_id and b in name_to_id
    ]
    min_w = mineral_pos_weight(train_ds).to(device)
    group_counts = np.bincount(train_ds.df["group_id"].to_numpy(), minlength=n_group).astype(np.float32)
    group_w = group_counts.mean() / np.clip(group_counts, 1.0, None)
    if meta_gid is not None:
        group_w[meta_gid] *= max(args.meta_group_w, 1.0)
    if sed_gid is not None:
        group_w[sed_gid] *= max(args.sed_group_w, 1.0)
    group_w = torch.tensor(group_w / group_w.mean(), dtype=torch.float32, device=device)
    crit_lith = nn.CrossEntropyLoss(weight=lith_w, label_smoothing=args.label_smoothing, reduction="none")
    crit_min = nn.BCEWithLogitsLoss(pos_weight=min_w)
    crit_group = nn.CrossEntropyLoss(weight=group_w, reduction="none")
    crit_seg = nn.CrossEntropyLoss()
    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone") and p.requires_grad]
    mineral_prior = build_lith_mineral_prior(maps, index_path).to(device)
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.lr * args.backbone_lr_mult})
    if head_params:
        param_groups.append({"params": head_params, "lr": args.lr})
    if not param_groups:
        raise RuntimeError("没有可训练参数")
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    seg_size = args.seg_size if args.seg_size > 0 else None

    best_score = -1.0
    history = []
    t0 = time.time()
    eval_kw = dict(
        group_lith_mask=group_lith_mask,
        sed_group_id=sed_gid,
        ign_group_id=ign_gid,
        meta_group_id=meta_gid,
        mineral_prior=mineral_prior,
        lambda_mlith_decode=args.lambda_mlith_decode,
        use_arcface=args.use_arcface,
        arcface_s=args.arcface_s,
        pair_index=pair_index_unique,
        pair_rerank_gap=args.pair_rerank_gap if args.lambda_pair_head > 0 else 0.0,
    )
    protect_floor = None
    if protect_heads:
        protect_floor = evaluate(model, val_loader, device, **eval_kw)
        print(
            "protect-floor "
            f"lith={protect_floor['lithology_acc']:.4f} top3={protect_floor['lithology_top3']:.4f} "
            f"sed={protect_floor['sed_lithology_acc']:.4f} ign={protect_floor['ign_lithology_acc']:.4f} "
            f"meta={protect_floor['meta_lithology_acc']:.4f} group={protect_floor['group_acc']:.4f}"
        )
        torch.save(
            {
                "model": model.state_dict(),
                "n_lithology": n_lith,
                "n_minerals": n_min,
                "n_group": n_group,
                "n_pairs": len(pair_index_unique),
                "pair_index": pair_index_unique,
                "use_gem": bool(args.use_gem),
                "use_arcface": bool(args.use_arcface),
                "arcface_s": args.arcface_s,
                "epoch": 0,
                "val": protect_floor,
                "has_seg": True,
                "image_size": args.image_size,
            },
            ckpt_dir / "best.pt",
        )
        if args.protect_hard:
            best_score = min(
                protect_floor["lithology_acc"],
                protect_floor["sed_lithology_acc"],
                protect_floor["ign_lithology_acc"],
                protect_floor["meta_lithology_acc"],
            )
        elif tune_groups == {"火成岩"}:
            best_score = protect_floor["ign_lithology_acc"]
        elif tune_groups == {"沉积岩"}:
            best_score = protect_floor["sed_lithology_acc"]
        else:
            best_score = protect_floor["meta_lithology_acc"]
        print("  saved teacher fallback", ckpt_dir / "best.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        if protect_heads:
            model.backbone.eval()
            model.group_head.eval()
            model.mineral_head.eval()
            model.seg_head.eval()
        running = 0.0
        n_seen = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            x = batch["image"].to(device, non_blocking=True)
            lith = batch["lithology"].to(device)
            group = batch["group"].to(device)
            minerals = batch["minerals"].to(device)
            mask = batch["mask"].to(device)
            contents = batch["contents"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(x, seg_out_size=seg_size)
            if args.use_arcface:
                lith_logits = arcface_logits(
                    out["feat"].float(), model.lithology_head.weight.float(), lith, args.arcface_s, args.arcface_m
                )
            else:
                lith_logits = out["lithology"].float()
            if args.mask_ce:
                lith_logits = constrain_lith_logits(lith_logits, group, group_lith_mask)
            lith_logits = lith_logits.clamp(-30, 30)
            allowed = group_lith_mask[group]
            p_in = (lith_logits.softmax(dim=1) * allowed.float()).sum(dim=1).clamp_min(1e-8)
            loss_hier = -p_in.log().mean()
            group_loss = crit_group(out["group"].float(), group)
            if meta_gid is not None and args.meta_group_w > 1.0:
                group_loss = torch.where(group == meta_gid, group_loss * args.meta_group_w, group_loss)
            if sed_gid is not None and args.sed_group_w > 1.0:
                group_loss = torch.where(group == sed_gid, group_loss * args.sed_group_w, group_loss)
            group_loss = group_loss.mean()
            lith_prob = lith_logits.softmax(dim=1)
            implied_group = (lith_prob @ group_lith_mask.float().transpose(0, 1)).clamp_min(1e-8)
            loss_gcons = -(implied_group / implied_group.sum(dim=1, keepdim=True)).gather(1, group.unsqueeze(1)).log().mean()
            lith_ce = crit_lith(lith_logits, lith)
            if sed_gid is not None and args.sed_lith_w > 1.0:
                lith_ce = torch.where(group == sed_gid, lith_ce * args.sed_lith_w, lith_ce)
            if ign_gid is not None and args.ign_lith_w > 1.0:
                lith_ce = torch.where(group == ign_gid, lith_ce * args.ign_lith_w, lith_ce)
            if meta_gid is not None and args.meta_lith_w > 1.0:
                lith_ce = torch.where(group == meta_gid, lith_ce * args.meta_lith_w, lith_ce)
            if args.focal_gamma > 0:
                pt = torch.exp(-lith_ce.detach().clamp(max=20))
                lith_ce = ((1.0 - pt) ** args.focal_gamma) * lith_ce
            lith_ce = lith_ce.mean()
            loss_mlith = mineral_lith_consistency_loss(
                lith_logits.float(), out["minerals"].float(), mineral_prior, lith
            )
            mask_t = mask
            if seg_size is not None:
                mask_t = F.interpolate(mask.unsqueeze(1).float(), size=seg_size, mode="nearest").squeeze(1).long()
            loss_pair_h = pair_expert_loss(out.get("pair"), lith, pair_index_unique)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss_min = crit_min(out["minerals"], minerals)
                loss_seg = crit_seg(out["seg"], mask_t)
                loss_content = (out["seg"].softmax(dim=1).mean(dim=(2, 3)) - contents).abs().mean()
            loss = (
                lith_ce
                + args.lambda_mineral * loss_min.float()
                + args.lambda_group * group_loss
                + args.lambda_seg * loss_seg.float()
                + args.lambda_content * loss_content.float()
                + args.lambda_hier * loss_hier
                + args.lambda_top3 * topk_margin_loss(lith_logits.float(), lith)
                + args.lambda_top1 * top1_margin_loss(lith_logits.float(), lith, margin=args.top1_margin)
                + args.lambda_pair * pairwise_margin_loss(
                    lith_logits.float(), lith, pair_index, margin=args.pair_margin
                )
                + args.lambda_gcons * loss_gcons
                + args.lambda_mlith * loss_mlith
                + args.lambda_pair_head * loss_pair_h
            )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if protect_heads:
                zero_frozen_class_grads(model, keep_lith_mask, keep_pair_mask)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            running += loss.item() * x.size(0)
            n_seen += x.size(0)
            pbar.set_postfix(loss=f"{running / max(n_seen, 1):.4f}")
        scheduler.step()
        eval_model = ema.ema if ema is not None else model
        val_m = evaluate(eval_model, val_loader, device, **eval_kw)
        if protect_heads and protect_floor is not None:
            slack = 1e-4
            ok = (
                val_m["sed_lithology_acc"] + slack >= protect_floor["sed_lithology_acc"]
                and val_m["ign_lithology_acc"] + slack >= protect_floor["ign_lithology_acc"]
                and val_m["group_acc"] + slack >= protect_floor["group_acc"]
                and val_m["lithology_top3"] + slack >= protect_floor["lithology_top3"]
                and val_m["lithology_acc"] + slack >= protect_floor["lithology_acc"]
                and val_m["meta_lithology_acc"] + slack >= protect_floor["meta_lithology_acc"]
            )
            if not ok:
                score = -1.0
                print("  skip ckpt (sed/ign/meta/group/top3/overall would drop vs teacher)")
            elif args.protect_hard:
                score = min(
                    val_m["lithology_acc"],
                    val_m["sed_lithology_acc"],
                    val_m["ign_lithology_acc"],
                    val_m["meta_lithology_acc"],
                )
            elif tune_groups == {"火成岩"}:
                score = val_m["ign_lithology_acc"]
            elif tune_groups == {"沉积岩"}:
                score = val_m["sed_lithology_acc"]
            else:
                score = val_m["meta_lithology_acc"]
        else:
            score = val_m["lithology_acc"] + 0.4 * val_m["lithology_top3"] + 0.2 * val_m["group_acc"]
        row = {"epoch": epoch, "train_loss": running / max(n_seen, 1), **{f"val_{k}": v for k, v in val_m.items() if k != "n"}}
        history.append(row)
        print(
            f"epoch {epoch}: loss={row['train_loss']:.4f} "
            f"lith_acc={val_m['lithology_acc']:.3f} top3={val_m['lithology_top3']:.3f} "
            f"sed={val_m['sed_lithology_acc']:.3f} ign={val_m['ign_lithology_acc']:.3f} "
            f"meta={val_m['meta_lithology_acc']:.3f} group_acc={val_m['group_acc']:.3f}"
        )
        if score > best_score:
            best_score = score
            ckpt = {
                "model": eval_model.state_dict(),
                "n_lithology": n_lith,
                "n_minerals": n_min,
                "n_group": n_group,
                "n_pairs": len(pair_index_unique),
                "pair_index": pair_index_unique,
                "use_gem": bool(args.use_gem),
                "use_arcface": bool(args.use_arcface),
                "arcface_s": args.arcface_s,
                "epoch": epoch,
                "val": val_m,
                "has_seg": True,
                "image_size": args.image_size,
            }
            torch.save(ckpt, ckpt_dir / "best.pt")
            print("  saved", ckpt_dir / "best.pt")

    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_m = evaluate(model, test_loader, device, **eval_kw)
    summary = {
        "device": str(device),
        "epochs": args.epochs,
        "best_epoch": ckpt["epoch"],
        "best_val": ckpt["val"],
        "test": test_m,
        "seconds": round(time.time() - t0, 1),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        "out_dir": str(out_dir),
        "resume": str(resume_path) if resume_path else None,
        "lambda_hier": args.lambda_hier,
        "lambda_group": args.lambda_group,
        "lambda_top3": args.lambda_top3,
        "lambda_top1": args.lambda_top1,
        "lambda_pair": args.lambda_pair,
        "lambda_gcons": args.lambda_gcons,
        "lambda_mlith": args.lambda_mlith,
        "lambda_mlith_decode": args.lambda_mlith_decode,
        "pair_margin": args.pair_margin,
        "focal_gamma": args.focal_gamma,
        "ign_lith_w": args.ign_lith_w,
        "meta_lith_w": args.meta_lith_w,
        "ign_sample_boost": args.ign_sample_boost,
        "meta_group_w": args.meta_group_w,
        "meta_sample_boost": args.meta_sample_boost,
        "sed_group_w": args.sed_group_w,
        "sed_lith_w": args.sed_lith_w,
        "sed_sample_boost": args.sed_sample_boost,
        "label_smoothing": args.label_smoothing,
        "balanced": bool(args.balanced),
        "rebalance_rare": bool(args.rebalance_rare),
        "focus_hard": bool(args.focus_hard),
        "use_all_labeled": bool(args.use_all_labeled),
        "use_gem": bool(args.use_gem),
        "use_arcface": bool(args.use_arcface),
        "protect_other": bool(args.protect_other),
        "protect_hard": bool(args.protect_hard),
        "align_informal": bool(args.align_informal),
        "tune_group": args.tune_group or None,
        "image_size": args.image_size,
        "history": history,
    }
    with open(out_dir / "train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("TEST", {k: round(v, 4) if isinstance(v, float) else v for k, v in test_m.items()})
    print("wrote", out_dir / "train_metrics.json")


if __name__ == "__main__":
    main()
