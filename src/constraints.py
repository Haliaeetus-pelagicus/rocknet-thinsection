"""Hierarchy mask, mineral prior, pair rerank, and vernacular-name collapse."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SLIDE_NAME_RE = re.compile(r"^[沉火变]\d+(.+?)(\d+)$")


def load_maps(maps_path: Path | None = None) -> dict:
    path = maps_path or (ROOT / "outputs" / "label_maps.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_group_lith_mask(maps: dict, index_path: Path | None = None) -> torch.Tensor:
    """[n_group, n_lithology]：信息表中该大类允许的岩性为 True。"""
    index_path = index_path or (ROOT / "outputs" / "dataset_index.csv")
    df = pd.read_csv(index_path)
    n_g = len(maps["group_classes"])
    n_l = len(maps["lithology_classes"])
    mask = torch.zeros(n_g, n_l, dtype=torch.bool)
    pairs = df.dropna(subset=["group_id", "lithology_id"]).drop_duplicates(["group_id", "lithology_id"])
    for _, row in pairs.iterrows():
        gi, li = int(row["group_id"]), int(row["lithology_id"])
        if 0 <= gi < n_g and 0 <= li < n_l:
            mask[gi, li] = True
    for g in range(n_g):
        if not bool(mask[g].any()):
            mask[g] = True
    return mask


def build_lith_mineral_prior(maps: dict, index_path: Path | None = None) -> torch.Tensor:
    """[n_lithology, n_minerals]：该岩性在信息表中出现过的矿物。"""
    index_path = index_path or (ROOT / "outputs" / "dataset_index.csv")
    df = pd.read_csv(index_path)
    n_l = len(maps["lithology_classes"])
    n_m = len(maps["mineral_classes"])
    m2i = maps["mineral_to_idx"]
    prior = torch.zeros(n_l, n_m, dtype=torch.float32)
    slides = df.drop_duplicates("slide")
    for _, row in slides.iterrows():
        li = int(row["lithology_id"])
        if li < 0 or li >= n_l:
            continue
        raw = row.get("minerals")
        if pd.isna(raw) or not str(raw).strip():
            continue
        for name in str(raw).split("|"):
            idx = m2i.get(name)
            if idx is not None:
                prior[li, idx] = 1.0
    return prior


def constrain_lith_logits(lith_logits: torch.Tensor, group_idx: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """按预测/真实大类屏蔽信息表中不存在的岩性。"""
    allowed = mask.to(device=lith_logits.device, dtype=torch.bool)[group_idx]
    fill = torch.finfo(lith_logits.dtype).min / 4
    return lith_logits.masked_fill(~allowed, fill)


def decode_group_and_lith(
    group_logits: torch.Tensor,
    lith_logits: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """联合解码：P(岩性)=Σ_g P(g)P(岩性|g)，避免大类硬屏蔽误伤岩性。

    返回 pred_group, lith_prob, group_prob。
    """
    group_prob = group_logits.softmax(dim=1)
    lith_prob = lith_logits.softmax(dim=1)
    allowed = mask.to(device=lith_logits.device, dtype=lith_prob.dtype)
    p_lg = lith_prob.unsqueeze(1) * allowed.unsqueeze(0)
    p_lg = p_lg / p_lg.sum(dim=2, keepdim=True).clamp_min(1e-8)
    joint_lith = (group_prob.unsqueeze(2) * p_lg).sum(dim=1)
    pred_group = group_prob.argmax(dim=1)
    return pred_group, joint_lith, group_prob


def unique_pair_index(pairs: list[tuple[str, str]], name_to_id: dict[str, int]) -> list[tuple[int, int]]:
    """去重后的无序混淆对 (i, j)，pair_head 正分表示更像 i。"""
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    for a, b in pairs:
        if a not in name_to_id or b not in name_to_id:
            continue
        i, j = name_to_id[a], name_to_id[b]
        if i == j:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def apply_pair_rerank(
    lith_prob: torch.Tensor,
    pair_logits: torch.Tensor | None,
    pair_index: list[tuple[int, int]],
    max_gap: float = 0.18,
) -> torch.Tensor:
    """Top-2 落在已知混淆对且差距较小时，用成对专家头重排。"""
    if pair_logits is None or not pair_index or pair_logits.numel() == 0:
        return lith_prob
    top2v, top2i = lith_prob.topk(2, dim=1)
    gap = top2v[:, 0] - top2v[:, 1]
    boosted = lith_prob.clone()
    n_pairs = min(pair_logits.size(1), len(pair_index))
    for k in range(n_pairs):
        i, j = pair_index[k]
        is_pair = ((top2i[:, 0] == i) & (top2i[:, 1] == j)) | ((top2i[:, 0] == j) & (top2i[:, 1] == i))
        swap = is_pair & (gap < max_gap)
        if not bool(swap.any()):
            continue
        prefer_i = pair_logits[:, k] >= 0
        winner = torch.where(prefer_i, torch.full_like(top2i[:, 0], i), torch.full_like(top2i[:, 0], j))
        rows = swap.nonzero(as_tuple=False).squeeze(1)
        boosted[rows, winner[rows]] = boosted[rows, winner[rows]] + 0.12
    boosted = boosted / boosted.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return boosted


def cosine_class_logits(feat: torch.Tensor, weight: torch.Tensor, scale: float = 16.0) -> torch.Tensor:
    feat = F.normalize(feat.float(), dim=1)
    w = F.normalize(weight.float(), dim=1)
    return scale * (feat @ w.t())


def arcface_logits(
    feat: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    scale: float = 16.0,
    margin: float = 0.15,
) -> torch.Tensor:
    cosine = cosine_class_logits(feat, weight, scale=1.0)
    if margin <= 0:
        return scale * cosine
    onehot = torch.zeros_like(cosine)
    onehot.scatter_(1, target.unsqueeze(1), 1.0)
    theta = cosine.clamp(-1 + 1e-7, 1 - 1e-7).acos()
    return scale * (onehot * (theta + margin).cos() + (1.0 - onehot) * cosine)


def apply_mineral_lith_prior(
    lith_prob: torch.Tensor,
    mineral_logits: torch.Tensor,
    prior: torch.Tensor,
    weight: float = 0.4,
) -> torch.Tensor:
    """用信息表岩性–矿物先验校正岩性后验：检测到的矿物更吻合的岩性得分更高。"""
    if weight <= 0:
        return lith_prob
    prior = prior.to(device=lith_prob.device, dtype=lith_prob.dtype)
    agr = mineral_logits.sigmoid() @ prior.transpose(0, 1)
    agr = agr / prior.sum(dim=1).clamp_min(1.0)
    boosted = lith_prob * agr.clamp_min(1e-4).pow(weight)
    return boosted / boosted.sum(dim=1, keepdim=True).clamp_min(1e-8)


def normalize_lith_name(name: str) -> str:
    s = (name or "").replace("夕线石", "矽线石").replace("夕线", "矽线").replace(" ", "")
    s = s.replace("（膨润土）", "").replace("(膨润土)", "")
    return s


def informal_from_slide(slide: str) -> str:
    s = normalize_lith_name(str(slide))
    m = SLIDE_NAME_RE.match(s)
    return m.group(1) if m else s


def build_informal_lith_aliases(index_path: Path | None = None) -> dict[str, list[str]]:
    """薄片编号俗名 → 信息表正式岩性，如 绿片岩→黝帘石阳起石片岩。"""
    index_path = index_path or (ROOT / "outputs" / "dataset_index.csv")
    df = pd.read_csv(index_path)
    buckets: dict[str, set[str]] = defaultdict(set)
    for _, row in df.drop_duplicates("slide").iterrows():
        lith = normalize_lith_name(str(row["lithology"]))
        informal = informal_from_slide(row["slide"])
        if informal:
            buckets[informal].add(lith)
    return {k: sorted(v) for k, v in buckets.items() if v and v != {k}}


def build_informal_collapse(
    lithology_classes: list[str],
    index_path: Path | None = None,
) -> dict[str, str]:
    """信息表细名若从未作为薄片俗名出现，且俗名本身是正式类，则解码时并入俗名。

    例如全部「矽线石钾长片麻岩」薄片编号都叫矽线石片麻岩 → 预测钾长时改报矽线石片麻岩。
    不影响俗名与正式名不同、且正式名也有独立薄片编号的类（如黑云母花岗岩）。
    """
    index_path = index_path or (ROOT / "outputs" / "dataset_index.csv")
    df = pd.read_csv(index_path)
    class_set = set(lithology_classes)
    lith_infs: dict[str, set[str]] = defaultdict(set)
    for _, row in df.drop_duplicates("slide").iterrows():
        lith = normalize_lith_name(str(row["lithology"]))
        lith_infs[lith].add(informal_from_slide(row["slide"]))
    collapse: dict[str, str] = {}
    for lith, infs in lith_infs.items():
        if lith in infs or len(infs) != 1:
            continue
        inf = next(iter(infs))
        if inf in class_set and inf != lith:
            collapse[lith] = inf
    return collapse


def apply_informal_collapse(lith_prob: torch.Tensor, pairs: list[tuple[int, int]]) -> torch.Tensor:
    """把细名概率并入对应俗名类，细名槽位置零。"""
    if not pairs:
        return lith_prob
    out = lith_prob.clone()
    for fine, coarse in pairs:
        if fine >= out.size(1) or coarse >= out.size(1):
            continue
        out[:, coarse] = out[:, coarse] + out[:, fine]
        out[:, fine] = 0
    return out / out.sum(dim=1, keepdim=True).clamp_min(1e-8)


def dump_constraints(out_path: Path, maps: dict, mask: torch.Tensor, aliases: dict[str, list[str]] | None = None) -> None:
    allowed = {}
    for gi, gname in enumerate(maps["group_classes"]):
        names = [maps["lithology_classes"][i] for i, ok in enumerate(mask[gi].tolist()) if ok]
        allowed[gname] = names
    payload = {"group_to_lithology": allowed}
    if aliases is not None:
        payload["informal_to_lithology"] = aliases
    try:
        payload["informal_collapse"] = build_informal_collapse(maps["lithology_classes"])
    except Exception:
        pass
    try:
        prior = build_lith_mineral_prior(maps)
        payload["lithology_mineral_prior"] = {
            maps["lithology_classes"][i]: [
                maps["mineral_classes"][j] for j, v in enumerate(prior[i].tolist()) if v > 0
            ]
            for i in range(prior.size(0))
        }
    except Exception:
        pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
