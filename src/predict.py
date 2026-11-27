"""Run one image through a saved checkpoint."""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .annotate_minerals import PALETTE, colorize_mask
from .constraints import (
    apply_informal_collapse,
    apply_mineral_lith_prior,
    apply_pair_rerank,
    build_group_lith_mask,
    build_informal_collapse,
    build_lith_mineral_prior,
    cosine_class_logits,
    decode_group_and_lith,
)
from .dataset import build_transforms
from .model import RockNet

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
ROUND8_CKPT = REPO / "第8次训练" / "最佳模型" / "model.pt"

# 第8次官方评测协议：八视角 → 联合后验 → 矿物先验 → 成对重排 0.32 → 俗名折叠 → 九宫格≥5票
TTA_VIEWS = 8
PAIR_RERANK_GAP = 0.32
MINERAL_PRIOR = 0.4
PHOTO_VOTE_MIN = 5

_RUNTIME = None


def load_model(ckpt_path: Path, device: torch.device):
    with open(ROOT / "outputs" / "label_maps.json", encoding="utf-8") as f:
        maps = json.load(f)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model"]
    use_gem = bool(ckpt.get("use_gem", False)) or ("pool.p" in sd)
    n_pairs = int(ckpt.get("n_pairs") or 0)
    if "pair_head.weight" in sd:
        n_pairs = int(sd["pair_head.weight"].shape[0])
    model = RockNet(
        ckpt["n_lithology"],
        ckpt["n_minerals"],
        ckpt["n_group"],
        pretrained=False,
        use_gem=use_gem,
        n_pairs=n_pairs,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print("checkpoint missing keys:", missing[:8])
    model.to(device)
    model.eval()
    group_lith_mask = build_group_lith_mask(maps)
    extra = {
        "use_arcface": bool(ckpt.get("use_arcface", False)),
        "arcface_s": float(ckpt.get("arcface_s", 16.0)),
        "pair_index": [tuple(p) for p in ckpt.get("pair_index") or []],
        "epoch": int(ckpt.get("epoch") or 0),
    }
    n2i = {n: i for i, n in enumerate(maps["lithology_classes"])}
    extra["informal_collapse"] = [
        (n2i[f], n2i[c])
        for f, c in build_informal_collapse(maps["lithology_classes"]).items()
        if f in n2i and c in n2i
    ]
    return model, maps, ckpt.get("image_size", 256), bool(ckpt.get("has_seg", "seg_head.0.weight" in sd)), group_lith_mask, extra


def checkpoint_path() -> Path:
    if ROUND8_CKPT.exists():
        return ROUND8_CKPT
    fallback = REPO / "第8次训练" / "checkpoints" / "best.pt"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"未找到第8次最佳模型: {ROUND8_CKPT}")


def get_runtime():
    global _RUNTIME
    if _RUNTIME is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = checkpoint_path()
        model, maps, image_size, has_seg, group_lith_mask, extra = load_model(ckpt_path, device)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        prior = build_lith_mineral_prior(maps).to(device)
        _RUNTIME = {
            "model": model,
            "maps": maps,
            "image_size": image_size,
            "device": device,
            "has_seg": has_seg,
            "group_lith_mask": group_lith_mask,
            "extra": extra,
            "mineral_prior": prior,
            "ckpt_path": ckpt_path,
            "epoch": int(extra.get("epoch") or 0),
        }
    return _RUNTIME


def _tta_views(x: torch.Tensor, n_views: int) -> list[torch.Tensor]:
    views = [x]
    if n_views >= 2:
        views.append(torch.flip(x, dims=[-1]))
    if n_views >= 3:
        views.append(torch.flip(x, dims=[-2]))
    if n_views >= 4:
        views.append(torch.rot90(x, 1, dims=[-2, -1]))
    if n_views >= 5:
        views.append(torch.rot90(x, 2, dims=[-2, -1]))
    if n_views >= 6:
        views.append(torch.rot90(x, 3, dims=[-2, -1]))
    if n_views >= 7:
        views.append(torch.flip(torch.rot90(x, 1, dims=[-2, -1]), dims=[-1]))
    if n_views >= 8:
        views.append(torch.flip(torch.rot90(x, 1, dims=[-2, -1]), dims=[-2]))
    return views[: max(1, n_views)]


def _lith_logits(out: dict, model, extra: dict) -> torch.Tensor:
    if extra.get("use_arcface"):
        return cosine_class_logits(out["feat"], model.lithology_head.weight, scale=float(extra.get("arcface_s", 16.0)))
    return out["lithology"]


def _overlay_b64(img: Image.Image, mask: np.ndarray, idx_to_name: dict[int, str]) -> str:
    rgb = np.array(img.convert("RGB"))
    vis = colorize_mask(rgb, mask, idx_to_name, alpha=0.5)
    buf = io.BytesIO()
    Image.fromarray(vis).save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _photo_key(filename: str) -> str:
    stem = Path(filename or "").stem
    # 切图文件名以 _行_列 结尾，同一视域的九张共享前缀
    parts = stem.rsplit("_", 2)
    if len(parts) == 3 and parts[1] in "123" and parts[2] in "123":
        return parts[0]
    return stem


@torch.no_grad()
def _average_views(model, x: torch.Tensor, extra: dict, n_views: int):
    liths, groups, mins, pairs = [], [], [], []
    base = None
    for i, view in enumerate(_tta_views(x, n_views)):
        out = model(view)
        if i == 0:
            base = out
        liths.append(_lith_logits(out, model, extra))
        groups.append(out["group"])
        mins.append(out["minerals"])
        if "pair" in out:
            pairs.append(out["pair"])
    pair = torch.stack(pairs).mean(0) if pairs else None
    return torch.stack(liths).mean(0), torch.stack(groups).mean(0), torch.stack(mins).mean(0), pair, base


def apply_photo_vote(results: list[dict], min_votes: int = PHOTO_VOTE_MIN) -> dict:
    """同一原视域至少 min_votes 张同名时，把该视域的定名改成多数类。"""
    from collections import Counter, defaultdict

    buckets: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(results):
        buckets[_photo_key(item.get("filename") or "")].append(i)
    notes = []
    applied_any = False
    for key, idxs in buckets.items():
        names = []
        for i in idxs:
            lith = (results[i].get("lithology") or [{}])[0].get("name")
            if lith:
                names.append(lith)
        if not names:
            continue
        winner, votes = Counter(names).most_common(1)[0]
        applied = len(idxs) >= 3 and votes >= min_votes
        if applied:
            applied_any = True
            for i in idxs:
                results[i]["voted_lithology"] = winner
                results[i]["vote_applied"] = True
        notes.append(
            {
                "view": key,
                "n": len(idxs),
                "winner": winner,
                "votes": int(votes),
                "applied": applied,
            }
        )
    return {"applied": applied_any, "min_votes": min_votes, "views": notes}


@torch.no_grad()
def predict_pil(img: Image.Image, mineral_thr: float = 0.45, topk: int = 5) -> dict:
    rt = get_runtime()
    model, maps, image_size, device = rt["model"], rt["maps"], rt["image_size"], rt["device"]
    tfm = build_transforms(image_size, train=False)
    rgb = img.convert("RGB")
    x = tfm(rgb).unsqueeze(0).to(device)
    extra = rt.get("extra") or {}
    lith_logits, group_logits, min_logits, pair_logits, out = _average_views(model, x, extra, TTA_VIEWS)
    mask = rt.get("group_lith_mask")
    if mask is not None:
        _, lith_prob_b, group_prob_b = decode_group_and_lith(group_logits, lith_logits, mask.to(device))
        lith_prob = lith_prob_b
        group_prob = group_prob_b[0]
    else:
        lith_prob = lith_logits.softmax(dim=1)
        group_prob = group_logits.softmax(dim=1)[0]
    prior = rt.get("mineral_prior")
    if prior is not None and MINERAL_PRIOR > 0:
        lith_prob = apply_mineral_lith_prior(lith_prob, min_logits, prior, MINERAL_PRIOR)
    if extra.get("pair_index") and pair_logits is not None:
        lith_prob = apply_pair_rerank(lith_prob, pair_logits, extra["pair_index"], max_gap=PAIR_RERANK_GAP)
    if extra.get("informal_collapse"):
        lith_prob = apply_informal_collapse(lith_prob, extra["informal_collapse"])
    lith_prob = lith_prob[0]
    min_prob = min_logits.sigmoid()[0]
    lith_top = torch.topk(lith_prob, k=min(topk, lith_prob.numel()))
    lithology = [
        {"name": maps["lithology_classes"][i], "prob": float(p)}
        for i, p in zip(lith_top.indices.tolist(), lith_top.values.tolist())
    ]
    groups = [
        {"name": name, "prob": float(group_prob[i])}
        for i, name in enumerate(maps["group_classes"])
    ]
    groups.sort(key=lambda d: d["prob"], reverse=True)
    minerals = []
    for i, p in enumerate(min_prob.tolist()):
        if p >= mineral_thr:
            minerals.append({"name": maps["mineral_classes"][i], "prob": float(p)})
    minerals.sort(key=lambda d: d["prob"], reverse=True)
    result = {
        "group": groups[0],
        "groups": groups,
        "lithology": lithology,
        "minerals": minerals,
        "mineral_threshold": mineral_thr,
        "device": str(device),
        "contents": [],
        "mineral_map": None,
        "model_round": 8,
        "model_epoch": rt.get("epoch"),
        "image_size": image_size,
        "tta_views": TTA_VIEWS,
        "pair_rerank_gap": PAIR_RERANK_GAP,
        "checkpoint": str(rt.get("ckpt_path") or ""),
    }
    if "seg" in out:
        seg = out["seg"][0]
        frac = seg.softmax(dim=0).mean(dim=(1, 2)).cpu().numpy()
        mask = seg.argmax(dim=0).cpu().numpy().astype(np.uint8)
        idx_to_name = {i + 1: n for i, n in enumerate(maps["mineral_classes"])}
        idx_to_name[0] = "其他"
        contents = []
        for i, p in enumerate(frac.tolist()):
            if i == 0:
                name = "其他/基质"
            else:
                name = maps["mineral_classes"][i - 1]
            if p >= 0.01:
                color = PALETTE.get(name if i else "其他", PALETTE["其他"])
                contents.append(
                    {
                        "name": name,
                        "frac": float(p),
                        "color": f"rgb({color[0]},{color[1]},{color[2]})",
                    }
                )
        contents.sort(key=lambda d: d["frac"], reverse=True)
        result["contents"] = contents
        result["mineral_map"] = _overlay_b64(rgb, mask, idx_to_name)
    return result


@torch.no_grad()
def predict_image(image_path: Path, mineral_thr: float = 0.45, topk: int = 5):
    img = Image.open(image_path).convert("RGB")
    result = predict_pil(img, mineral_thr=mineral_thr, topk=topk)
    result["image"] = str(image_path)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="镜下图片路径")
    parser.add_argument("--thr", type=float, default=0.45, help="矿物判定阈值")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()
    result = predict_image(Path(args.image), mineral_thr=args.thr, topk=args.topk)
    show = {k: v for k, v in result.items() if k not in ("mineral_map",)}
    print(json.dumps(show, ensure_ascii=False, indent=2))
    print("\n岩性:", result["lithology"][0]["name"], f"({result['lithology'][0]['prob']:.2%})")
    print("大类:", result["group"]["name"], f"({result['group']['prob']:.2%})")
    print("矿物:", "、".join(m["name"] for m in result["minerals"]) or "（低于阈值）")
    if result["contents"]:
        print("含量:", "，".join(f"{c['name']} {c['frac']:.1%}" for c in result["contents"][:8]))


if __name__ == "__main__":
    main()
