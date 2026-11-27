"""Build weak mineral masks. These masks are not expert pixel labels."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
MASK_DIR = OUT_DIR / "masks"
PREVIEW_DIR = OUT_DIR / "annotation_previews"

FELSIC = {
    "石英",
    "斜长石",
    "钾长石",
    "碱性长石",
    "正长石",
    "透长石",
    "长石",
    "白云母",
    "绢云母",
}

PALETTE = {
    "其他": (96, 96, 96),
    "石英": (236, 236, 232),
    "斜长石": (168, 206, 230),
    "钾长石": (236, 204, 110),
    "碱性长石": (228, 186, 96),
    "正长石": (220, 176, 88),
    "透长石": (210, 190, 130),
    "长石": (190, 200, 210),
    "黑云母": (118, 72, 32),
    "白云母": (214, 222, 206),
    "金云母": (176, 120, 48),
    "绢云母": (200, 210, 196),
    "云母": (160, 150, 120),
    "角闪石": (42, 82, 52),
    "阳起石": (64, 128, 78),
    "透闪石": (120, 160, 140),
    "蓝闪石": (64, 96, 176),
    "辉石": (92, 132, 84),
    "透辉石": (78, 140, 96),
    "单斜辉石": (86, 128, 90),
    "斜方辉石": (110, 130, 70),
    "紫苏辉石": (120, 108, 64),
    "霓辉石": (40, 110, 90),
    "橄榄石": (154, 176, 86),
    "绿泥石": (68, 132, 72),
    "绿帘石": (132, 168, 52),
    "黝帘石": (150, 170, 90),
    "蛇纹石": (90, 140, 90),
    "海绿石": (56, 120, 80),
    "石榴石": (196, 110, 130),
    "方解石": (228, 118, 118),
    "白云石": (186, 186, 204),
    "不透明矿物": (24, 24, 24),
    "磁铁矿": (16, 16, 16),
    "钛铁矿": (28, 24, 32),
    "赤铁矿": (148, 48, 36),
    "岩屑": (142, 112, 82),
    "蓝晶石": (120, 150, 210),
    "红柱石": (210, 140, 140),
    "矽线石": (200, 190, 170),
    "十字石": (150, 110, 60),
    "堇青石": (140, 150, 190),
    "硬绿泥石": (80, 110, 70),
}

FAMILY_ALIAS = {
    "霓石": "辉石",
    "钛辉石": "辉石",
    "绿辉石": "辉石",
    "钙铁榴石": "石榴石",
    "钙铝榴石": "石榴石",
    "多硅白云母": "白云母",
    "粘土矿物": "岩屑",
    "蒙脱石": "岩屑",
    "高岭石": "岩屑",
}


def trap(val: np.ndarray, lo: float, hi: float, margin: float = 12.0) -> np.ndarray:
    x = val.astype(np.float32)
    left = np.clip((x - (lo - margin)) / max(margin, 1e-6), 0, 1)
    right = np.clip(((hi + margin) - x) / max(margin, 1e-6), 0, 1)
    return left * right


def mineral_score(name: str, hsv: np.ndarray, rgb: np.ndarray, local_std: np.ndarray) -> np.ndarray:
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    greenness = (g.astype(np.float32) - np.maximum(r, b).astype(np.float32)) / 255.0
    yellowness = (r.astype(np.float32) + g.astype(np.float32) - 2 * b.astype(np.float32)) / 510.0
    redness = (r.astype(np.float32) - np.maximum(g, b).astype(np.float32)) / 255.0
    key = FAMILY_ALIAS.get(name, name)

    if key in ("不透明矿物", "磁铁矿", "钛铁矿"):
        return trap(v, 0, 45, 18) * trap(s, 0, 70, 20)
    if key == "赤铁矿":
        return trap(h, 0, 18, 8) * trap(s, 50, 255, 20) * trap(v, 30, 140, 20)
    if key == "黑云母" or key == "金云母":
        return trap(h, 5, 28, 8) * trap(s, 35, 255, 20) * trap(v, 25, 150, 20)
    if key in ("绿泥石", "蛇纹石", "海绿石", "阳起石", "硬绿泥石"):
        return np.clip(greenness, 0, 1) * trap(s, 25, 255, 20) * trap(v, 30, 180, 25)
    if key in ("角闪石", "蓝闪石"):
        blue = trap(h, 90, 130, 15) if key == "蓝闪石" else 0
        return np.maximum(np.clip(greenness, 0, 1) * trap(v, 15, 120, 20), blue) * trap(s, 20, 255, 20)
    if key in ("辉石", "透辉石", "单斜辉石", "斜方辉石", "紫苏辉石", "霓辉石"):
        return trap(h, 30, 85, 15) * trap(s, 18, 180, 20) * trap(v, 50, 200, 25)
    if key == "橄榄石":
        return trap(h, 22, 50, 12) * trap(s, 12, 140, 18) * trap(v, 80, 230, 25)
    if key in ("绿帘石", "黝帘石"):
        return trap(h, 28, 70, 12) * trap(s, 40, 255, 20) * trap(v, 50, 190, 20)
    if key == "石榴石":
        return trap(h, 150, 179, 12) * trap(s, 20, 160, 20) * trap(v, 70, 210, 20) + trap(h, 0, 12, 8) * trap(s, 20, 140, 20)
    if key == "方解石":
        stain = trap(h, 0, 16, 8) * trap(s, 40, 255, 20) * trap(v, 80, 230, 20)
        gray = trap(s, 0, 40, 12) * trap(v, 90, 230, 20)
        return np.maximum(stain, gray * 0.6)
    if key == "白云石":
        return trap(s, 0, 45, 12) * trap(v, 90, 220, 20)
    if key == "岩屑":
        return trap(s, 15, 140, 18) * trap(v, 50, 170, 25) * (0.4 + 0.6 * local_std)
    if key == "蓝晶石":
        return trap(h, 90, 130, 15) * trap(s, 15, 160, 20) * trap(v, 70, 220, 20)
    if key == "红柱石":
        return trap(h, 0, 20, 10) * trap(s, 15, 140, 18) * trap(v, 90, 220, 20)
    if key == "钾长石" or key == "碱性长石" or key == "正长石" or key == "透长石":
        yellow_stain = trap(h, 18, 40, 10) * trap(s, 25, 180, 20) * trap(v, 120, 255, 20)
        cream = trap(s, 0, 50, 12) * trap(v, 130, 255, 20) * np.clip(yellowness, 0, 1)
        return np.maximum(yellow_stain, cream)
    if key == "斜长石" or key == "长石":
        return trap(s, 0, 45, 12) * trap(v, 90, 230, 20) * (0.35 + 0.65 * local_std)
    if key == "石英":
        return trap(s, 0, 40, 12) * trap(v, 140, 255, 20) * (0.7 + 0.3 * (1.0 - local_std))
    if key in ("白云母", "绢云母"):
        return trap(s, 0, 55, 12) * trap(v, 130, 255, 20)
    if key == "矽线石":
        return trap(s, 0, 50, 12) * trap(v, 120, 240, 20)
    if key == "十字石":
        return trap(h, 10, 30, 10) * trap(s, 30, 180, 20) * trap(v, 40, 160, 20)
    if key == "堇青石":
        return trap(h, 100, 140, 15) * trap(s, 10, 80, 15) * trap(v, 80, 210, 20)
    # 回退：浅色无特征
    return trap(s, 0, 60, 15) * trap(v, 70, 230, 25) * 0.35


def _local_std(gray: np.ndarray, k: int = 7) -> np.ndarray:
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (k, k))
    var = cv2.blur((g - mean) ** 2, (k, k))
    std = np.sqrt(np.clip(var, 0, None))
    mx = float(std.max()) or 1.0
    return std / mx


def annotate_array(rgb: np.ndarray, contents: dict[str, float], mineral_to_idx: dict[str, int], size: int = 256) -> np.ndarray:
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    local_std = _local_std(gray)
    names = [n for n, f in contents.items() if n in mineral_to_idx and f > 0]
    mask = np.zeros((size, size), dtype=np.uint8)
    if not names:
        return mask

    scores = {n: mineral_score(n, hsv, img, local_std) for n in names}
    n_pix = size * size
    quotas = {n: int(round(float(contents[n]) * n_pix)) for n in names}
    # 含量不足 100% 的部分保持为背景(0)；仅当配额超过全图像素时从主矿物扣回
    excess = sum(quotas.values()) - n_pix
    if excess > 0:
        major = max(names, key=lambda n: contents[n])
        quotas[major] = max(0, quotas[major] - excess)

    assigned = np.zeros((size, size), dtype=bool)
    distinctive = [n for n in names if n not in FELSIC]
    colorless = [n for n in names if n in FELSIC]
    order = distinctive + colorless

    for name in order:
        k = quotas.get(name, 0)
        if k <= 0:
            continue
        score = scores[name].copy()
        score[assigned] = -1e9
        flat = score.ravel()
        k = min(k, int((~assigned).sum()))
        if k <= 0:
            break
        idx = np.argpartition(flat, -k)[-k:]
        ys, xs = np.unravel_index(idx, score.shape)
        mask[ys, xs] = mineral_to_idx[name] + 1
        assigned[ys, xs] = True
    return mask


def colorize_mask(rgb: np.ndarray, mask: np.ndarray, idx_to_name: dict[int, str], alpha: float = 0.48) -> np.ndarray:
    base = cv2.resize(rgb, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    overlay = base.copy()
    for mid, name in idx_to_name.items():
        color = PALETTE.get(name, PALETTE["其他"])
        sel = mask == mid
        if not sel.any():
            continue
        overlay[sel] = overlay[sel] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
    out = np.clip(overlay, 0, 255).astype(np.uint8)
    return out


def mask_file(rel_path: str) -> Path:
    return MASK_DIR / Path(rel_path).with_suffix(".png")


def parse_contents(raw) -> dict:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return {}
    if isinstance(raw, dict):
        return raw
    s = str(raw).strip()
    if not s:
        return {}
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return {}


def main():
    index = pd.read_csv(OUT_DIR / "dataset_index.csv")
    with open(OUT_DIR / "label_maps.json", encoding="utf-8") as f:
        maps = json.load(f)
    mineral_to_idx = maps["mineral_to_idx"]
    idx_to_name = {i + 1: n for n, i in mineral_to_idx.items()}
    idx_to_name[0] = "其他"

    preview_budget = {"火成岩": 4, "沉积岩": 4, "变质岩": 4}
    previewed = {k: 0 for k in preview_budget}
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    n_skip = 0
    for _, row in tqdm(index.iterrows(), total=len(index), desc="annotate"):
        contents = parse_contents(row.get("mineral_contents"))
        rel = row["path"]
        src = ROOT / rel
        if not src.exists():
            n_skip += 1
            continue
        rgb = np.array(Image.open(src).convert("RGB"))
        mask = annotate_array(rgb, contents, mineral_to_idx)
        dst = mask_file(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask, mode="L").save(dst)
        n_ok += 1
        group = row["group"]
        if previewed.get(group, 99) < preview_budget.get(group, 0) and contents:
            overlay = colorize_mask(rgb, mask, idx_to_name)
            vis = np.concatenate(
                [cv2.resize(rgb, (mask.shape[1], mask.shape[0])), overlay],
                axis=1,
            )
            Image.fromarray(vis).save(PREVIEW_DIR / f"{group}_{previewed[group]}_{Path(rel).stem}.jpg", quality=90)
            previewed[group] += 1

    print(f"annotated={n_ok} skipped={n_skip} previews={PREVIEW_DIR}")


if __name__ == "__main__":
    main()
