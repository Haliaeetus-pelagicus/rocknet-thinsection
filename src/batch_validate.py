"""Score a checkpoint on the photograph-held-out tiles."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .constraints import (
    apply_informal_collapse,
    apply_mineral_lith_prior,
    apply_pair_rerank,
    build_informal_collapse,
    build_informal_lith_aliases,
    build_lith_mineral_prior,
    cosine_class_logits,
    decode_group_and_lith,
    informal_from_slide,
    normalize_lith_name,
)
from .dataset import build_transforms
from .predict import load_model

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
VAL_ROOT = WORKSPACE / "验证集"
OUT_DIR = VAL_ROOT / "鉴定结果"

GROUP_FOLDERS = {
    "沉积岩": VAL_ROOT / "沉积岩（占27.23%）",
    "火成岩": VAL_ROOT / "火成岩（占比25.23%）",
    "变质岩": VAL_ROOT / "变质岩（占比20.93%）",
}
ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PHOTO_RE = re.compile(r"^([沉火变])(\d+)(.+?)(\d+-\d+)$")


def _parse_photo_id(stem: str) -> str:
    parts = stem.rsplit("_", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return parts[0]
    return stem


def _normalize_lith_name(name: str) -> str:
    return normalize_lith_name(name)


def parse_true_lithology(
    stem: str,
    lithology_classes: list[str],
    aliases: dict[str, list[str]] | None = None,
) -> str:
    """优先用文件名中的完整俗名，避免把 硅质岩屑砂岩 截成 硅质岩。"""
    photo_id = _normalize_lith_name(_parse_photo_id(stem))
    class_norm = [_normalize_lith_name(n) for n in lithology_classes]
    raw_by_norm = {n: raw for raw, n in zip(lithology_classes, class_norm)}
    alias_keys = {_normalize_lith_name(k) for k in (aliases or {})}

    informal = ""
    m = PHOTO_RE.match(photo_id)
    if m:
        informal = _normalize_lith_name(m.group(3))
    if not informal:
        informal = informal_from_slide(photo_id)

    if informal in raw_by_norm:
        return raw_by_norm[informal]
    if informal in alias_keys:
        return informal
    for raw, name in zip(lithology_classes, class_norm):
        if name and informal and name == informal:
            return raw
    return informal


def lithology_is_correct(
    true_name: str,
    pred_name: str,
    lithology_classes: list[str],
    aliases: dict[str, list[str]] | None = None,
) -> bool:
    true_n = _normalize_lith_name(true_name)
    pred_n = _normalize_lith_name(pred_name)
    if not true_n or not pred_n:
        return False
    if true_n == pred_n:
        return True
    class_set = {_normalize_lith_name(n) for n in lithology_classes}
    if true_n in class_set:
        return False
    if true_n in pred_n and len(true_n) >= 2:
        return True
    allowed = {_normalize_lith_name(x) for x in (aliases or {}).get(true_n, [])}
    return pred_n in allowed


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


PHOTO_TILE_RE = re.compile(r"^(.+)_([123])_([123])$")


def photo_key(filename: str) -> str:
    stem = Path(filename).stem
    m = PHOTO_TILE_RE.match(stem)
    return m.group(1) if m else stem


def apply_photo_vote(rows: list[dict], lithology_classes: list[str], aliases: dict | None, min_votes: int = 5) -> list[dict]:
    """同一原视域切图多数表决岩性，票数足够时回写到各切图。"""
    from collections import Counter, defaultdict

    buckets: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[photo_key(row["filename"])].append(i)
    n_fix = 0
    for idxs in buckets.values():
        if len(idxs) < 3:
            continue
        names = [rows[i]["pred_lithology"] for i in idxs if rows[i].get("pred_lithology")]
        if not names:
            continue
        winner, votes = Counter(names).most_common(1)[0]
        if votes < min_votes:
            continue
        for i in idxs:
            if rows[i].get("pred_lithology") == winner:
                continue
            rows[i]["pred_lithology"] = winner
            rows[i]["lithology_correct"] = lithology_is_correct(
                rows[i].get("true_lithology") or "", winner, lithology_classes, aliases
            )
            n_fix += 1
    if n_fix:
        print(f"  photo-vote reset {n_fix} tiles")
    return rows


def top3_correct(
    row: dict,
    lithology_classes: list[str] | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> bool:
    true = row.get("true_lithology") or ""
    if not true:
        return False
    if row.get("lithology_correct"):
        return True
    classes = lithology_classes or []
    for part in (row.get("lithology_top3") or "").split("；"):
        part = part.strip()
        if not part:
            continue
        name = part.rsplit(" ", 1)[0].strip()
        if lithology_is_correct(true, name, classes, aliases):
            return True
    return False


def per_lithology_stats(
    rows: list[dict],
    lithology_classes: list[str] | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> list[dict]:
    buckets: dict[str, dict] = {}
    for r in rows:
        name = r.get("true_lithology") or "（未能解析）"
        b = buckets.setdefault(name, {"name": name, "n": 0, "group_ok": 0, "lith_ok": 0, "top3_ok": 0})
        b["n"] += 1
        b["group_ok"] += int(bool(r.get("group_correct")))
        b["lith_ok"] += int(bool(r.get("lithology_correct")))
        b["top3_ok"] += int(top3_correct(r, lithology_classes, aliases))
    out = []
    for b in buckets.values():
        n = b["n"]
        out.append(
            {
                "name": b["name"],
                "n": n,
                "group_acc": b["group_ok"] / n if n else 0.0,
                "lithology_acc": b["lith_ok"] / n if n else 0.0,
                "lithology_top3_acc": b["top3_ok"] / n if n else 0.0,
            }
        )
    out.sort(key=lambda d: (-d["lithology_acc"], d["name"]))
    return out


def _row_class_acc(row: dict, lith_map: dict[str, dict]) -> dict:
    key = row.get("true_lithology") or "（未能解析）"
    return lith_map.get(key) or {
        "group_acc": 0.0,
        "lithology_acc": 0.0,
        "lithology_top3_acc": 0.0,
        "n": 0,
    }


class ImageFolderDataset(Dataset):
    def __init__(self, paths: list[Path], image_size: int):
        self.paths = paths
        self.image_size = image_size
        self.tfm = build_transforms(image_size, train=False)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        try:
            img = Image.open(path).convert("RGB")
            tensor = self.tfm(img)
            ok = True
        except Exception:
            tensor = torch.zeros(3, self.image_size, self.image_size)
            ok = False
        return tensor, str(path), ok


def collect_images(folder: Path) -> list[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED]
    files.sort(key=lambda p: p.name)
    return files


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


def _lith_logits(out: dict, model, extra: dict | None) -> torch.Tensor:
    extra = extra or {}
    if extra.get("use_arcface"):
        return cosine_class_logits(out["feat"], model.lithology_head.weight, scale=float(extra.get("arcface_s", 16.0)))
    return out["lithology"]


@torch.no_grad()
def _tta_logits(model, x: torch.Tensor, extra: dict | None = None, n_views: int = 4) -> tuple:
    liths, groups, mins, pairs = [], [], [], []
    last = None
    for v in _tta_views(x, n_views):
        out = model(v)
        last = out
        liths.append(_lith_logits(out, model, extra))
        groups.append(out["group"])
        mins.append(out["minerals"])
        if "pair" in out:
            pairs.append(out["pair"])
    pair = torch.stack(pairs).mean(0) if pairs else None
    return torch.stack(liths).mean(0), torch.stack(groups).mean(0), torch.stack(mins).mean(0), pair, last


@torch.no_grad()
def infer_group(
    model,
    maps: dict,
    device: torch.device,
    image_size: int,
    true_group: str,
    paths: list[Path],
    batch_size: int,
    mineral_thr: float,
    topk: int,
    group_lith_mask: torch.Tensor | None = None,
    aliases: dict[str, list[str]] | None = None,
    tta: bool = False,
    mineral_prior: torch.Tensor | None = None,
    lambda_mlith_decode: float = 0.0,
    extra: dict | None = None,
    tta_views: int = 4,
    pair_rerank_gap: float = 0.18,
) -> list[dict]:
    def collate(batch):
        tensors, path_strs, oks = zip(*batch)
        return torch.stack(list(tensors), 0), list(path_strs), torch.tensor(oks)

    loader = DataLoader(
        ImageFolderDataset(paths, image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    lith_names = maps["lithology_classes"]
    group_names = maps["group_classes"]
    mineral_names = maps["mineral_classes"]
    rows: list[dict] = []

    for batch, path_strs, oks in tqdm(loader, desc=true_group, unit="batch"):
        valid_idx = [i for i, ok in enumerate(oks.tolist()) if ok]
        preds_by_i: dict[int, dict] = {}
        if valid_idx:
            x = batch[valid_idx].to(device, non_blocking=True)
            if tta:
                lith_logits, group_logits, min_logits, pair_logits, out_seg = _tta_logits(
                    model, x, extra=extra, n_views=tta_views
                )
            else:
                out_seg = model(x)
                group_logits = out_seg["group"]
                lith_logits = _lith_logits(out_seg, model, extra)
                min_logits = out_seg["minerals"]
                pair_logits = out_seg.get("pair")
            if group_lith_mask is not None:
                group_topi, lith_prob, group_prob = decode_group_and_lith(group_logits, lith_logits, group_lith_mask)
                if mineral_prior is not None and lambda_mlith_decode > 0:
                    lith_prob = apply_mineral_lith_prior(lith_prob, min_logits, mineral_prior, lambda_mlith_decode)
                    group_topi = group_prob.argmax(dim=1)
                if extra and extra.get("pair_index") and pair_logits is not None:
                    lith_prob = apply_pair_rerank(
                        lith_prob, pair_logits, extra["pair_index"], max_gap=pair_rerank_gap
                    )
                if extra and extra.get("informal_collapse"):
                    lith_prob = apply_informal_collapse(lith_prob, extra["informal_collapse"])
                group_topv = group_prob.gather(1, group_topi.unsqueeze(1)).squeeze(1)
            else:
                group_prob = group_logits.softmax(dim=1)
                group_topv, group_topi = group_prob.max(dim=1)
                lith_prob = lith_logits.softmax(dim=1)
            min_prob = min_logits.sigmoid()
            k = min(topk, lith_prob.shape[1])
            lith_topv, lith_topi = torch.topk(lith_prob, k=k, dim=1)
            frac = None
            if "seg" in out_seg:
                frac = out_seg["seg"].softmax(dim=1).mean(dim=(2, 3)).cpu().numpy()

            lith_topv = lith_topv.cpu().numpy()
            lith_topi = lith_topi.cpu().numpy()
            group_topv = group_topv.cpu().numpy()
            group_topi = group_topi.cpu().numpy()
            min_prob = min_prob.cpu().numpy()

            for j, i in enumerate(valid_idx):
                minerals = [
                    {"name": mineral_names[m], "prob": float(p)}
                    for m, p in enumerate(min_prob[j].tolist())
                    if p >= mineral_thr
                ]
                minerals.sort(key=lambda d: d["prob"], reverse=True)
                contents = []
                if frac is not None:
                    for m, p in enumerate(frac[j].tolist()):
                        if p < 0.01:
                            continue
                        name = "其他/基质" if m == 0 else mineral_names[m - 1]
                        contents.append({"name": name, "frac": float(p)})
                    contents.sort(key=lambda d: d["frac"], reverse=True)
                lithology = [
                    {"name": lith_names[int(idx)], "prob": float(p)}
                    for idx, p in zip(lith_topi[j], lith_topv[j])
                ]
                preds_by_i[i] = {
                    "pred_group": group_names[int(group_topi[j])],
                    "pred_group_prob": float(group_topv[j]),
                    "lithology": lithology,
                    "minerals": minerals,
                    "contents": contents,
                }

        for i, path_str in enumerate(path_strs):
            path = Path(path_str)
            true_lith = parse_true_lithology(path.stem, lith_names, aliases)
            item = preds_by_i.get(i)
            if item is None:
                rows.append(
                    {
                        "filename": path.name,
                        "path": str(path),
                        "true_group": true_group,
                        "true_lithology": true_lith,
                        "pred_group": "",
                        "pred_group_prob": 0.0,
                        "group_correct": False,
                        "pred_lithology": "",
                        "pred_lithology_prob": 0.0,
                        "lithology_correct": False,
                        "lithology_top3": "",
                        "minerals": "",
                        "contents": "",
                        "error": "无法读取图片",
                    }
                )
                continue
            pred_lith = item["lithology"][0]["name"] if item["lithology"] else ""
            pred_lith_p = item["lithology"][0]["prob"] if item["lithology"] else 0.0
            top3 = "；".join(f"{d['name']} {pct(d['prob'])}" for d in item["lithology"][:3])
            minerals = "、".join(f"{d['name']} {pct(d['prob'])}" for d in item["minerals"])
            contents = "；".join(f"{d['name']} {pct(d['frac'])}" for d in item["contents"][:8])
            lith_ok = lithology_is_correct(true_lith, pred_lith, lith_names, aliases)
            rows.append(
                {
                    "filename": path.name,
                    "path": str(path),
                    "true_group": true_group,
                    "true_lithology": true_lith,
                    "pred_group": item["pred_group"],
                    "pred_group_prob": item["pred_group_prob"],
                    "group_correct": item["pred_group"] == true_group,
                    "pred_lithology": pred_lith,
                    "pred_lithology_prob": pred_lith_p,
                    "lithology_correct": lith_ok,
                    "lithology_top3": top3,
                    "minerals": minerals or "（低于阈值）",
                    "contents": contents,
                    "error": "",
                }
            )
    return rows


def _thumb_bytes(path: Path, size: int = 96) -> bytes | None:
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((size, size))
        canvas = Image.new("RGB", (size, size), (245, 245, 245))
        x = (size - img.width) // 2
        y = (size - img.height) // 2
        canvas.paste(img, (x, y))
        buf = BytesIO()
        canvas.save(buf, format="JPEG", quality=70)
        return buf.getvalue()
    except Exception:
        return None


def _excel_styles():
    header_font = Font(name="微软雅黑", bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill("solid", fgColor="1F4E79")
    thin = Border(
        left=Side(style="thin", color="D0D7DE"),
        right=Side(style="thin", color="D0D7DE"),
        top=Side(style="thin", color="D0D7DE"),
        bottom=Side(style="thin", color="D0D7DE"),
    )
    wrap = Alignment(wrap_text=True, vertical="center")
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ok_fill = PatternFill("solid", fgColor="E3F4E8")
    bad_fill = PatternFill("solid", fgColor="FCE8E6")
    mid_fill = PatternFill("solid", fgColor="FFF4D5")
    return header_font, header_fill, thin, wrap, center, ok_fill, bad_fill, mid_fill


def _acc_fill(acc: float, ok_fill, mid_fill, bad_fill):
    if acc >= 0.8:
        return ok_fill
    if acc >= 0.5:
        return mid_fill
    return bad_fill


def write_excel(
    group: str,
    rows: list[dict],
    out_path: Path,
    thumb_dir: Path,
    lithology_classes: list[str] | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> None:
    n = len(rows)
    n_g = sum(1 for r in rows if r["group_correct"])
    n_l = sum(1 for r in rows if r["lithology_correct"])
    n_t3 = sum(1 for r in rows if top3_correct(r, lithology_classes, aliases))
    lith_stats = per_lithology_stats(rows, lithology_classes, aliases)
    lith_map = {d["name"]: d for d in lith_stats}
    header_font, header_fill, thin, wrap, center, ok_fill, bad_fill, mid_fill = _excel_styles()
    body_font = Font(name="微软雅黑", size=10)
    title_font = Font(name="微软雅黑", bold=True, size=14)

    wb = Workbook()
    ws_sum = wb.active
    ws_sum.title = "正确率统计"
    ws_sum["A1"] = f"{group}验证集正确率"
    ws_sum["A1"].font = title_font
    ws_sum.merge_cells("A1:F1")
    ws_sum["A2"] = (
        f"共 {n} 张　大类正确率 {n_g}/{n} = {pct(n_g / n if n else 0)}　"
        f"岩性正确率 {n_l}/{n} = {pct(n_l / n if n else 0)}　"
        f"岩性Top3正确率 {n_t3}/{n} = {pct(n_t3 / n if n else 0)}"
    )
    ws_sum.merge_cells("A2:F2")
    ws_sum["A2"].font = body_font
    sum_headers = ["岩性", "样本数", "大类正确率", "岩性正确率", "岩性Top3正确率", "占本类比例"]
    for col, h in enumerate(sum_headers, 1):
        cell = ws_sum.cell(4, col, h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = thin
    for r_i, st in enumerate(lith_stats, start=5):
        vals = [
            st["name"],
            st["n"],
            pct(st["group_acc"]),
            pct(st["lithology_acc"]),
            pct(st["lithology_top3_acc"]),
            pct(st["n"] / n if n else 0),
        ]
        for col, val in enumerate(vals, 1):
            cell = ws_sum.cell(r_i, col, val)
            cell.font = body_font
            cell.alignment = center
            cell.border = thin
        ws_sum.cell(r_i, 3).fill = _acc_fill(st["group_acc"], ok_fill, mid_fill, bad_fill)
        ws_sum.cell(r_i, 4).fill = _acc_fill(st["lithology_acc"], ok_fill, mid_fill, bad_fill)
        ws_sum.cell(r_i, 5).fill = _acc_fill(st["lithology_top3_acc"], ok_fill, mid_fill, bad_fill)
    for i, w in enumerate([28, 12, 16, 16, 18, 14], 1):
        ws_sum.column_dimensions[get_column_letter(i)].width = w
    ws_sum.auto_filter.ref = f"A4:F{4 + len(lith_stats)}"
    ws_sum.freeze_panes = "A5"

    ws = wb.create_sheet(group)
    headers = [
        "镜下照片",
        "序号",
        "文件名",
        "真实大类",
        "真实岩性",
        "预测大类",
        "大类置信度",
        "大类是否正确",
        "该岩性大类正确率",
        "预测岩性",
        "岩性置信度",
        "岩性是否正确",
        "该岩性定名正确率",
        "该岩性Top3正确率",
        "岩性Top3",
        "预测矿物",
        "矿物面积含量",
        "备注",
    ]

    ws.append(headers)
    for col, _h in enumerate(headers, 1):
        cell = ws.cell(1, col)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = thin
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows) + 1}"
    ws.row_dimensions[1].height = 24

    widths = [14, 8, 42, 12, 22, 12, 12, 14, 18, 22, 12, 14, 18, 18, 36, 36, 36, 16]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    group_dir = thumb_dir / group
    group_dir.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(tqdm(rows, desc=f"Excel {group}", unit="img"), start=2):
        st = _row_class_acc(row, lith_map)
        values = [
            "",
            i - 1,
            row["filename"],
            row["true_group"],
            row["true_lithology"],
            row["pred_group"],
            pct(row["pred_group_prob"]) if row["pred_group"] else "",
            "正确" if row["group_correct"] else "错误",
            pct(st["group_acc"]),
            row["pred_lithology"],
            pct(row["pred_lithology_prob"]) if row["pred_lithology"] else "",
            "正确" if row["lithology_correct"] else "错误",
            pct(st["lithology_acc"]),
            pct(st["lithology_top3_acc"]),
            row["lithology_top3"],
            row["minerals"],
            row["contents"],
            row.get("error") or "",
        ]
        for col, val in enumerate(values, 1):
            cell = ws.cell(i, col, val)
            cell.font = body_font
            cell.alignment = wrap if col >= 15 else center
            cell.border = thin
        ws.cell(i, 8).fill = ok_fill if row["group_correct"] else bad_fill
        ws.cell(i, 9).fill = _acc_fill(st["group_acc"], ok_fill, mid_fill, bad_fill)
        ws.cell(i, 12).fill = ok_fill if row["lithology_correct"] else bad_fill
        ws.cell(i, 13).fill = _acc_fill(st["lithology_acc"], ok_fill, mid_fill, bad_fill)
        ws.cell(i, 14).fill = _acc_fill(st["lithology_top3_acc"], ok_fill, mid_fill, bad_fill)
        ws.row_dimensions[i].height = 72

        thumb_path = group_dir / f"{i-1:04d}_{Path(row['filename']).stem}.jpg"
        if not thumb_path.exists():
            blob = _thumb_bytes(Path(row["path"]), size=96)
            if blob:
                thumb_path.write_bytes(blob)
        if thumb_path.exists():
            img = XLImage(str(thumb_path))
            img.width = 68
            img.height = 68
            ws.add_image(img, f"A{i}")

    wb.save(out_path)
    print(f"wrote {out_path.name}  n={n}  group_acc={n_g/n:.1%}  lith_acc={n_l/n:.1%}")


def _acc_cls(acc: float) -> str:
    if acc >= 0.8:
        return "ok"
    if acc >= 0.5:
        return "mid"
    return "bad"


def write_html(
    group: str,
    rows: list[dict],
    out_path: Path,
    lithology_classes: list[str] | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> None:
    n = len(rows)
    n_g = sum(1 for r in rows if r["group_correct"])
    n_l = sum(1 for r in rows if r["lithology_correct"])
    n_t3 = sum(1 for r in rows if top3_correct(r, lithology_classes, aliases))
    n_err = sum(1 for r in rows if r.get("error"))
    lith_stats = per_lithology_stats(rows, lithology_classes, aliases)
    lith_map = {d["name"]: d for d in lith_stats}

    def esc(s: str) -> str:
        return (
            str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='UTF-8'/>",
        f"<title>{esc(group)}验证集鉴定结果</title>",
        "<style>",
        "body{font-family:'Microsoft YaHei',sans-serif;margin:24px;background:#f6f7f9;color:#1b1f24;}",
        "h1{font-size:22px;margin:0 0 8px;}",
        "h2{font-size:16px;margin:20px 0 8px;}",
        ".meta{color:#57606a;margin-bottom:16px;}",
        "table{border-collapse:collapse;width:100%;background:#fff;margin-bottom:20px;}",
        "th{background:#1f4e79;color:#fff;padding:8px;font-weight:600;}",
        "table.detail th{position:sticky;top:0;z-index:1;}",
        "td{border:1px solid #d0d7de;padding:8px;vertical-align:middle;font-size:13px;}",
        "tr:nth-child(even){background:#f8fafc;}",
        "img.thumb{width:160px;height:160px;object-fit:contain;background:#111;display:block;}",
        ".ok{background:#e3f4e8;text-align:center;font-weight:600;}",
        ".mid{background:#fff4d5;text-align:center;font-weight:600;}",
        ".bad{background:#fce8e6;text-align:center;font-weight:600;}",
        ".name{word-break:break-all;max-width:220px;}",
        "</style></head><body>",
        f"<h1>{esc(group)}验证集鉴定结果</h1>",
        (
            f"<p class='meta'>共 {n} 张切图　大类正确率 {n_g}/{n} = {pct(n_g / n if n else 0)}　"
            f"岩性正确率 {n_l}/{n} = {pct(n_l / n if n else 0)}　"
            f"岩性Top3正确率 {n_t3}/{n} = {pct(n_t3 / n if n else 0)}"
            + (f"　读图失败 {n_err}" if n_err else "")
            + "　模型：训练集 outputs/checkpoints/best.pt</p>"
        ),
        "<h2>各岩性正确率</h2>",
        "<table><thead><tr>",
        "<th>岩性</th><th>样本数</th><th>大类正确率</th><th>岩性正确率</th><th>岩性Top3正确率</th>",
        "</tr></thead><tbody>",
    ]
    for st in lith_stats:
        parts.append(
            "<tr>"
            f"<td>{esc(st['name'])}</td>"
            f"<td style='text-align:center'>{st['n']}</td>"
            f"<td class='{_acc_cls(st['group_acc'])}'>{pct(st['group_acc'])}</td>"
            f"<td class='{_acc_cls(st['lithology_acc'])}'>{pct(st['lithology_acc'])}</td>"
            f"<td class='{_acc_cls(st['lithology_top3_acc'])}'>{pct(st['lithology_top3_acc'])}</td>"
            "</tr>"
        )
    parts.extend(
        [
            "</tbody></table>",
            "<h2>逐张鉴定明细</h2>",
            "<table class='detail'><thead><tr>",
            "<th>序号</th><th>镜下照片</th><th>文件名</th><th>真实岩性</th>",
            "<th>预测大类</th><th>大类判定</th><th>该岩性大类正确率</th>",
            "<th>预测岩性</th><th>岩性判定</th><th>该岩性定名正确率</th><th>该岩性Top3正确率</th>",
            "<th>岩性 Top3</th><th>预测矿物</th><th>矿物面积含量</th>",
            "</tr></thead><tbody>",
        ]
    )
    for i, row in enumerate(rows, start=1):
        st = _row_class_acc(row, lith_map)
        try:
            img_rel = Path(os.path.relpath(row["path"], start=str(out_path.parent)))
        except ValueError:
            img_rel = Path(row["path"])
        gcls = "ok" if row["group_correct"] else "bad"
        lcls = "ok" if row["lithology_correct"] else "bad"
        gtxt = "正确" if row["group_correct"] else "错误"
        ltxt = "正确" if row["lithology_correct"] else "错误"
        gpred = (
            f"{esc(row['pred_group'])} {pct(row['pred_group_prob'])}"
            if row["pred_group"]
            else esc(row.get("error") or "")
        )
        lpred = (
            f"{esc(row['pred_lithology'])} {pct(row['pred_lithology_prob'])}"
            if row["pred_lithology"]
            else ""
        )
        parts.append(
            "<tr>"
            f"<td>{i}</td>"
            f"<td><img class='thumb' loading='lazy' src='{esc(img_rel.as_posix())}' alt='{esc(row['filename'])}'/></td>"
            f"<td class='name'>{esc(row['filename'])}</td>"
            f"<td>{esc(row['true_lithology'])}</td>"
            f"<td>{gpred}</td>"
            f"<td class='{gcls}'>{gtxt}</td>"
            f"<td class='{_acc_cls(st['group_acc'])}'>{pct(st['group_acc'])}</td>"
            f"<td>{lpred}</td>"
            f"<td class='{lcls}'>{ltxt}</td>"
            f"<td class='{_acc_cls(st['lithology_acc'])}'>{pct(st['lithology_acc'])}</td>"
            f"<td class='{_acc_cls(st['lithology_top3_acc'])}'>{pct(st['lithology_top3_acc'])}</td>"
            f"<td>{esc(row['lithology_top3'])}</td>"
            f"<td>{esc(row['minerals'])}</td>"
            f"<td>{esc(row['contents'])}</td>"
            "</tr>"
        )
    parts.append("</tbody></table></body></html>")
    out_path.write_text("".join(parts), encoding="utf-8")
    print(f"wrote {out_path.name}")


def summarize(
    all_rows: dict[str, list[dict]],
    lithology_classes: list[str] | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> dict:
    summary = {"groups": {}, "overall": {}}
    all_flat = []
    for group, rows in all_rows.items():
        n = len(rows)
        n_g = sum(1 for r in rows if r["group_correct"])
        n_l = sum(1 for r in rows if r["lithology_correct"])
        n_t3 = sum(1 for r in rows if top3_correct(r, lithology_classes, aliases))
        summary["groups"][group] = {
            "n": n,
            "group_acc": n_g / n if n else 0.0,
            "lithology_acc": n_l / n if n else 0.0,
            "lithology_top3_acc": n_t3 / n if n else 0.0,
            "by_lithology": per_lithology_stats(rows, lithology_classes, aliases),
        }
        all_flat.extend(rows)
    n = len(all_flat)
    summary["overall"] = {
        "n": n,
        "group_acc": sum(1 for r in all_flat if r["group_correct"]) / n if n else 0.0,
        "lithology_acc": sum(1 for r in all_flat if r["lithology_correct"]) / n if n else 0.0,
        "lithology_top3_acc": sum(1 for r in all_flat if top3_correct(r, lithology_classes, aliases)) / n if n else 0.0,
    }
    return summary


@torch.no_grad()
def infer_probs(
    model,
    maps: dict,
    device: torch.device,
    image_size: int,
    paths: list[Path],
    batch_size: int,
    extra: dict | None,
    tta_views: int,
    desc: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    def collate(batch):
        tensors, path_strs, oks = zip(*batch)
        return torch.stack(list(tensors), 0), list(path_strs), torch.tensor(oks)

    loader = DataLoader(
        ImageFolderDataset(paths, image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    n_lith = len(maps["lithology_classes"])
    n_group = len(maps["group_classes"])
    n_min = len(maps["mineral_classes"])
    lith_ps, group_ps, min_ls, pair_ls, frac_ls = [], [], [], [], []
    has_pair = False
    has_frac = False
    for batch, _path_strs, oks in tqdm(loader, desc=desc, unit="batch"):
        bsz = batch.size(0)
        lith_b = torch.zeros(bsz, n_lith)
        group_b = torch.zeros(bsz, n_group)
        min_b = torch.zeros(bsz, n_min)
        pair_b = None
        frac_b = None
        valid_idx = [i for i, ok in enumerate(oks.tolist()) if ok]
        if valid_idx:
            x = batch[valid_idx].to(device, non_blocking=True)
            if tta_views > 1:
                lith_logits, group_logits, min_logits, pair_logits, out_seg = _tta_logits(
                    model, x, extra=extra, n_views=tta_views
                )
            else:
                out_seg = model(x)
                lith_logits = _lith_logits(out_seg, model, extra)
                group_logits = out_seg["group"]
                min_logits = out_seg["minerals"]
                pair_logits = out_seg.get("pair")
            lith_b[valid_idx] = lith_logits.softmax(dim=1).cpu()
            group_b[valid_idx] = group_logits.softmax(dim=1).cpu()
            min_b[valid_idx] = min_logits.cpu()
            if pair_logits is not None:
                has_pair = True
                pair_b = torch.zeros(bsz, pair_logits.size(1))
                pair_b[valid_idx] = pair_logits.cpu()
            if "seg" in out_seg:
                has_frac = True
                frac = out_seg["seg"].softmax(dim=1).mean(dim=(2, 3)).cpu()
                frac_b = torch.zeros(bsz, frac.size(1))
                frac_b[valid_idx] = frac
        lith_ps.append(lith_b)
        group_ps.append(group_b)
        min_ls.append(min_b)
        pair_ls.append(pair_b)
        frac_ls.append(frac_b)
    lith_p = torch.cat(lith_ps, 0)
    group_p = torch.cat(group_ps, 0)
    min_l = torch.cat(min_ls, 0)
    pair_l = None
    if has_pair:
        pair_dim = next(p.size(1) for p in pair_ls if p is not None)
        pair_chunks = [p if p is not None else torch.zeros(lith_ps[i].size(0), pair_dim) for i, p in enumerate(pair_ls)]
        pair_l = torch.cat(pair_chunks, 0)
    frac = None
    if has_frac:
        frac_dim = next(f.size(1) for f in frac_ls if f is not None)
        frac_chunks = [f if f is not None else torch.zeros(lith_ps[i].size(0), frac_dim) for i, f in enumerate(frac_ls)]
        frac = torch.cat(frac_chunks, 0)
    return lith_p, group_p, min_l, pair_l, frac


def rows_from_probs(
    paths: list[Path],
    true_group: str,
    maps: dict,
    lith_p: torch.Tensor,
    group_p: torch.Tensor,
    min_logits: torch.Tensor,
    pair_logits: torch.Tensor | None,
    frac: torch.Tensor | None,
    group_lith_mask: torch.Tensor,
    aliases,
    mineral_prior,
    lambda_mlith_decode: float,
    mineral_thr: float,
    topk: int,
    extra: dict | None,
    pair_rerank_gap: float,
) -> list[dict]:
    lith_names = maps["lithology_classes"]
    group_names = maps["group_classes"]
    mineral_names = maps["mineral_classes"]
    device = group_lith_mask.device
    lith_logits = lith_p.clamp_min(1e-8).log().to(device)
    group_logits = group_p.clamp_min(1e-8).log().to(device)
    group_topi, lith_prob, group_prob = decode_group_and_lith(group_logits, lith_logits, group_lith_mask)
    if mineral_prior is not None and lambda_mlith_decode > 0:
        lith_prob = apply_mineral_lith_prior(lith_prob, min_logits.to(device), mineral_prior, lambda_mlith_decode)
        group_topi = group_prob.argmax(dim=1)
    if extra and extra.get("pair_index") and pair_logits is not None:
        lith_prob = apply_pair_rerank(lith_prob, pair_logits.to(device), extra["pair_index"], max_gap=pair_rerank_gap)
    if extra and extra.get("informal_collapse"):
        lith_prob = apply_informal_collapse(lith_prob, extra["informal_collapse"])
    group_topv = group_prob.gather(1, group_topi.unsqueeze(1)).squeeze(1)
    k = min(topk, lith_prob.shape[1])
    lith_topv, lith_topi = torch.topk(lith_prob, k=k, dim=1)
    min_prob = min_logits.sigmoid()
    lith_topv = lith_topv.cpu().numpy()
    lith_topi = lith_topi.cpu().numpy()
    group_topv = group_topv.cpu().numpy()
    group_topi = group_topi.cpu().numpy()
    min_prob_np = min_prob.numpy()
    frac_np = frac.numpy() if frac is not None else None
    rows = []
    for i, path in enumerate(paths):
        true_lith = parse_true_lithology(path.stem, lith_names, aliases)
        if float(lith_p[i].sum()) <= 0:
            rows.append(
                {
                    "filename": path.name,
                    "path": str(path),
                    "true_group": true_group,
                    "true_lithology": true_lith,
                    "pred_group": "",
                    "pred_group_prob": 0.0,
                    "group_correct": False,
                    "pred_lithology": "",
                    "pred_lithology_prob": 0.0,
                    "lithology_correct": False,
                    "lithology_top3": "",
                    "minerals": "",
                    "contents": "",
                    "error": "无法读取图片",
                }
            )
            continue
        minerals = [
            {"name": mineral_names[m], "prob": float(p)}
            for m, p in enumerate(min_prob_np[i].tolist())
            if p >= mineral_thr
        ]
        minerals.sort(key=lambda d: d["prob"], reverse=True)
        contents = []
        if frac_np is not None:
            for m, p in enumerate(frac_np[i].tolist()):
                if p < 0.01:
                    continue
                name = "其他/基质" if m == 0 else mineral_names[m - 1]
                contents.append({"name": name, "frac": float(p)})
            contents.sort(key=lambda d: d["frac"], reverse=True)
        lithology = [
            {"name": lith_names[int(idx)], "prob": float(p)}
            for idx, p in zip(lith_topi[i], lith_topv[i])
        ]
        pred_lith = lithology[0]["name"] if lithology else ""
        pred_lith_p = lithology[0]["prob"] if lithology else 0.0
        top3 = "；".join(f"{d['name']} {pct(d['prob'])}" for d in lithology[:3])
        lith_ok = lithology_is_correct(true_lith, pred_lith, lith_names, aliases)
        pred_group = group_names[int(group_topi[i])]
        rows.append(
            {
                "filename": path.name,
                "path": str(path),
                "true_group": true_group,
                "true_lithology": true_lith,
                "pred_group": pred_group,
                "pred_group_prob": float(group_topv[i]),
                "group_correct": pred_group == true_group,
                "pred_lithology": pred_lith,
                "pred_lithology_prob": pred_lith_p,
                "lithology_correct": lith_ok,
                "lithology_top3": top3,
                "minerals": "、".join(f"{d['name']} {pct(d['prob'])}" for d in minerals) or "（低于阈值）",
                "contents": "；".join(f"{d['name']} {pct(d['frac'])}" for d in contents[:8]),
                "error": "",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--thr", type=float, default=0.45)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "outputs" / "checkpoints" / "best.pt")
    parser.add_argument("--out-dir", type=Path, default=None, help="验证表输出目录，默认 验证集/鉴定结果")
    parser.add_argument("--skip-infer", action="store_true", help="仅根据已有 JSON 重新导出表格")
    parser.add_argument("--tta", action="store_true", help="测试时翻转/旋转平均 logits")
    parser.add_argument("--lambda-mlith-decode", type=float, default=0.4, help="矿物先验校正强度，0 关闭")
    parser.add_argument("--tta-views", type=int, default=8)
    parser.add_argument("--extra-ckpts", type=Path, nargs="*", default=[], help="与主模型概率集成的额外权重")
    parser.add_argument("--ens-weights", type=str, default="", help="逗号分隔权重，对应 ckpt + extra-ckpts")
    parser.add_argument("--pair-rerank-gap", type=float, default=0.18)
    parser.add_argument("--photo-vote", action="store_true", help="同一原视域切图多数表决岩性")
    parser.add_argument("--photo-vote-min", type=int, default=5, help="照片级投票最少票数")
    args = parser.parse_args()

    result_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    result_dir.mkdir(parents=True, exist_ok=True)
    json_path = result_dir / "all_results.json"
    thumb_dir = result_dir / "thumbs"
    aliases = build_informal_lith_aliases()
    with open(ROOT / "outputs" / "label_maps.json", encoding="utf-8") as f:
        lith_names = json.load(f)["lithology_classes"]

    if args.skip_infer and json_path.exists():
        all_rows = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpts = [args.ckpt] + list(args.extra_ckpts or [])
        if args.ens_weights:
            weights = [float(x) for x in args.ens_weights.split(",")]
            if len(weights) != len(ckpts):
                raise ValueError(f"ens-weights 数量 {len(weights)} 与模型数 {len(ckpts)} 不一致")
        else:
            weights = [1.0] * len(ckpts)
        wsum = sum(weights) or 1.0
        weights = [w / wsum for w in weights]
        print(f"device={device}  ckpts={[str(p) for p in ckpts]}  weights={weights}")
        tta_views = args.tta_views if args.tta else 1
        mineral_prior = None
        all_rows = {}
        primary_extra = None
        for group, folder in GROUP_FOLDERS.items():
            if not folder.exists():
                raise FileNotFoundError(folder)
            paths = collect_images(folder)
            print(f"{group}: {len(paths)} 张")
            acc_lith = acc_group = acc_min = None
            pair_logits = None
            frac = None
            maps = None
            mask_dev = None
            extra = None
            for ci, ckpt_path in enumerate(ckpts):
                model, maps, image_size, has_seg, group_lith_mask, extra = load_model(ckpt_path, device)
                extra = dict(extra or {})
                n2i = {n: i for i, n in enumerate(maps["lithology_classes"])}
                extra["informal_collapse"] = [
                    (n2i[f], n2i[c])
                    for f, c in build_informal_collapse(maps["lithology_classes"]).items()
                    if f in n2i and c in n2i
                ]
                if mineral_prior is None:
                    mineral_prior = build_lith_mineral_prior(maps).to(device)
                lith_names = maps["lithology_classes"]
                print(f"  model={ckpt_path.name} image_size={image_size} tta_views={tta_views}")
                lith_p, group_p, min_l, pair_l, frac_i = infer_probs(
                    model,
                    maps,
                    device,
                    image_size,
                    paths,
                    args.batch_size,
                    extra,
                    tta_views,
                    group,
                )
                w = weights[ci]
                acc_lith = lith_p * w if acc_lith is None else acc_lith + lith_p * w
                acc_group = group_p * w if acc_group is None else acc_group + group_p * w
                acc_min = min_l * w if acc_min is None else acc_min + min_l * w
                if ci == 0:
                    pair_logits = pair_l
                    frac = frac_i
                    primary_extra = extra
                    mask_dev = group_lith_mask.to(device)
                del model
                torch.cuda.empty_cache()
            group_rows = rows_from_probs(
                paths,
                group,
                maps,
                acc_lith,
                acc_group,
                acc_min,
                pair_logits,
                frac,
                mask_dev,
                aliases,
                mineral_prior,
                args.lambda_mlith_decode,
                args.thr,
                args.topk,
                primary_extra,
                args.pair_rerank_gap,
            )
            if args.photo_vote:
                group_rows = apply_photo_vote(group_rows, maps["lithology_classes"], aliases, args.photo_vote_min)
            all_rows[group] = group_rows
        json_path.write_text(json.dumps(all_rows, ensure_ascii=False), encoding="utf-8")
        print("wrote", json_path)

    summary = summarize(all_rows, lith_names, aliases)
    (result_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {
        "overall": summary["overall"],
        "groups": {
            name: {k: v for k, v in stats.items() if k != "by_lithology"}
            for name, stats in summary["groups"].items()
        },
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))

    for group, rows in all_rows.items():
        write_excel(group, rows, result_dir / f"{group}鉴定结果.xlsx", thumb_dir, lith_names, aliases)
        write_html(group, rows, result_dir / f"{group}鉴定结果.html", lith_names, aliases)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
