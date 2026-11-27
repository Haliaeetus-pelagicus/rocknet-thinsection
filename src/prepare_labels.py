"""Build the tile index from the teaching tables."""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .minerals import extract_mineral_contents, extract_minerals, minerals_from_lithology

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
IMAGE_DIRS = {
    "变质岩": ROOT / "变质岩（占比74.07%）",
    "沉积岩": ROOT / "沉积岩（占比72.77%）",
    "火成岩": ROOT / "火成岩（占比74.77%）",
}


def _split_ids(value) -> list[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in re.split(r"[\n\r,，;；]+", str(value)) if x.strip()]


def _cell(row, idx) -> str:
    if idx >= len(row):
        return ""
    v = row.iloc[idx]
    if pd.isna(v):
        return ""
    return str(v).strip()


def _normalize_id(text: str) -> str:
    t = (text or "").strip()
    t = t.replace("夕线石", "矽线石")
    t = t.replace("（膨润土）", "").replace("(膨润土)", "")
    t = t.replace(" ", "")
    return t


def _index_images() -> dict[str, list[Path]]:
    """photo_id -> image paths。文件名形如 变1糜棱岩1-1_1_1.jpg"""
    mapping: dict[str, list[Path]] = defaultdict(list)
    for group, folder in IMAGE_DIRS.items():
        if not folder.exists():
            raise FileNotFoundError(f"找不到图片目录: {folder}")
        for p in folder.glob("*.jpg"):
            stem = p.stem
            parts = stem.rsplit("_", 2)
            if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                photo_id = parts[0]
            else:
                photo_id = stem
            mapping[photo_id].append(p)
            norm = _normalize_id(photo_id)
            if norm != photo_id:
                mapping[norm].append(p)
    return mapping


def _parse_metamorphic(photo_index: dict[str, list[Path]]) -> list[dict]:
    df = pd.read_excel(ROOT / "变质岩教学薄片照片信息表.xlsx", header=None)
    records = []
    for i in range(3, len(df)):
        row = df.iloc[i]
        slide = _cell(row, 1)
        if not slide:
            continue
        lithology = _cell(row, 3) or _cell(row, 2)
        photos = _split_ids(row.iloc[4])
        mineral_text = [_cell(row, 5), _cell(row, 6), _cell(row, 7)]
        minerals = extract_minerals(mineral_text + [lithology])
        minerals = _merge(minerals, minerals_from_lithology(lithology))
        contents = extract_mineral_contents(mineral_text)
        records.extend(
            _expand_photos(
                group="变质岩",
                slide=slide,
                rock_class=_cell(row, 2),
                lithology=lithology,
                photos=photos,
                minerals=minerals,
                mineral_contents=contents,
                photo_index=photo_index,
            )
        )
    return records


def _parse_igneous(photo_index: dict[str, list[Path]]) -> list[dict]:
    df = pd.read_excel(ROOT / "火成岩教学薄片照片信息表.xlsx", header=None)
    records = []
    for i in range(3, len(df)):
        row = df.iloc[i]
        slide = _cell(row, 1)
        if not slide:
            continue
        lithology = _cell(row, 3) or _cell(row, 2)
        photos = _split_ids(row.iloc[4])
        mineral_text = [_cell(row, 5), _cell(row, 6), _cell(row, 7)]
        minerals = extract_minerals(mineral_text + [lithology])
        minerals = _merge(minerals, minerals_from_lithology(lithology))
        contents = extract_mineral_contents(mineral_text)
        records.extend(
            _expand_photos(
                group="火成岩",
                slide=slide,
                rock_class=_cell(row, 2),
                lithology=lithology,
                photos=photos,
                minerals=minerals,
                mineral_contents=contents,
                photo_index=photo_index,
            )
        )
    return records


def _parse_sedimentary(photo_index: dict[str, list[Path]]) -> list[dict]:
    records = []
    df = pd.read_excel(ROOT / "沉积岩教学薄片照片信息表.xlsx", sheet_name="碎屑岩图像信息表", header=None)
    for i in range(4, len(df)):
        row = df.iloc[i]
        slide = _cell(row, 1)
        if not slide:
            continue
        lithology = _cell(row, 3) or _cell(row, 2)
        photos = _split_ids(row.iloc[4])
        mineral_text = [_cell(row, 5), _cell(row, 6), _cell(row, 7)]
        minerals = extract_minerals(mineral_text + [lithology])
        minerals = _merge(minerals, minerals_from_lithology(lithology))
        contents = extract_mineral_contents(mineral_text)
        records.extend(
            _expand_photos(
                group="沉积岩",
                slide=slide,
                rock_class=_cell(row, 2),
                lithology=lithology,
                photos=photos,
                minerals=minerals,
                mineral_contents=contents,
                photo_index=photo_index,
            )
        )

    df = pd.read_excel(ROOT / "沉积岩教学薄片照片信息表.xlsx", sheet_name="内源沉积岩图像信息表", header=None)
    for i in range(5, len(df)):
        row = df.iloc[i]
        slide = _cell(row, 1)
        if not slide:
            continue
        name_dunham = _cell(row, 3)
        name_zeng = _cell(row, 4)
        lithology = name_zeng or name_dunham or _cell(row, 2)
        photos = _split_ids(row.iloc[5])
        mineral_text = [_cell(row, 6), _cell(row, 13), lithology]
        minerals = extract_minerals(mineral_text)
        minerals = _merge(minerals, minerals_from_lithology(lithology))
        contents = extract_mineral_contents(mineral_text)
        records.extend(
            _expand_photos(
                group="沉积岩",
                slide=slide,
                rock_class=_cell(row, 2),
                lithology=lithology,
                photos=photos,
                minerals=minerals,
                mineral_contents=contents,
                photo_index=photo_index,
            )
        )
    return records


def _merge(a: list[str], b: list[str]) -> list[str]:
    seen = set()
    out = []
    for x in a + b:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _expand_photos(
    group: str,
    slide: str,
    rock_class: str,
    lithology: str,
    photos: list[str],
    minerals: list[str],
    mineral_contents: dict,
    photo_index: dict[str, list[Path]],
) -> list[dict]:
    rows = []
    used_photos = photos or [slide]
    content_json = json.dumps(mineral_contents or {}, ensure_ascii=False)
    for photo_id in used_photos:
        paths = photo_index.get(photo_id) or photo_index.get(_normalize_id(photo_id))
        if not paths:
            continue
        for p in sorted(paths):
            rows.append(
                {
                    "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                    "abs_path": str(p),
                    "group": group,
                    "slide": slide,
                    "photo_id": photo_id,
                    "rock_class": rock_class,
                    "lithology": lithology,
                    "minerals": "|".join(minerals),
                    "mineral_contents": content_json,
                }
            )
    return rows


def _split_by_slide(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    slides = df.drop_duplicates("slide")[["slide", "lithology", "group"]].copy()
    rare = slides.groupby("lithology").filter(lambda g: len(g) < 2)
    rest = slides.groupby("lithology").filter(lambda g: len(g) >= 2)

    train_slides, hold_slides = [], []
    if len(rest):
        try:
            tr, ho = train_test_split(
                rest,
                test_size=0.30,
                random_state=seed,
                stratify=rest["lithology"],
            )
        except ValueError:
            tr, ho = train_test_split(rest, test_size=0.30, random_state=seed)
        train_slides.extend(tr["slide"].tolist())
        hold_slides.extend(ho["slide"].tolist())

    train_slides.extend(rare["slide"].tolist())

    hold = slides[slides["slide"].isin(hold_slides)]
    if len(hold) >= 4:
        try:
            va, te = train_test_split(
                hold,
                test_size=0.50,
                random_state=seed,
                stratify=hold["lithology"],
            )
        except ValueError:
            va, te = train_test_split(hold, test_size=0.50, random_state=seed)
        val_slides = set(va["slide"])
        test_slides = set(te["slide"])
    else:
        val_slides = set(hold_slides)
        test_slides = set()

    train_set = set(train_slides)

    def assign(slide: str) -> str:
        if slide in val_slides:
            return "val"
        if slide in test_slides:
            return "test"
        return "train"

    df = df.copy()
    df["split"] = df["slide"].map(assign)
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    photo_index = _index_images()
    records = []
    records.extend(_parse_metamorphic(photo_index))
    records.extend(_parse_igneous(photo_index))
    records.extend(_parse_sedimentary(photo_index))
    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("没有匹配到任何图片，请检查信息表与文件夹是否对应。")
    df = df.drop_duplicates("path").reset_index(drop=True)

    # 把表中未列出但属于同一薄片的切图补上（如 1-9）
    used = set(df["path"])
    slide_meta = (
        df.drop_duplicates("slide")[["group", "slide", "rock_class", "lithology", "minerals", "mineral_contents"]]
        .set_index("slide")
        .to_dict("index")
    )
    extra = []
    for photo_id, paths in photo_index.items():
        for p in paths:
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if rel in used:
                continue
            slide = None
            candidates = [
                s
                for s in slide_meta
                if photo_id.startswith(s) or _normalize_id(photo_id).startswith(_normalize_id(s))
            ]
            if candidates:
                slide = max(candidates, key=len)
            if slide is None:
                continue
            meta = slide_meta[slide]
            extra.append(
                {
                    "path": rel,
                    "abs_path": str(p),
                    "group": meta["group"],
                    "slide": slide,
                    "photo_id": photo_id,
                    "rock_class": meta["rock_class"],
                    "lithology": meta["lithology"],
                    "minerals": meta["minerals"],
                    "mineral_contents": meta.get("mineral_contents", "{}"),
                }
            )
            used.add(rel)
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)

    old_index = OUT_DIR / "dataset_index.csv"
    maps_path = OUT_DIR / "label_maps.json"
    if old_index.exists():
        old_df = pd.read_csv(old_index)
        split_map = old_df.drop_duplicates("slide").set_index("slide")["split"].to_dict()
        df["split"] = df["slide"].map(split_map)
        df["split"] = df["split"].fillna("train")
    else:
        df = _split_by_slide(df)

    lithology_classes = sorted(df["lithology"].unique().tolist())
    group_classes = ["火成岩", "沉积岩", "变质岩"]
    mineral_counter: Counter[str] = Counter()
    for ms in df.drop_duplicates("slide")["minerals"]:
        if ms:
            mineral_counter.update(ms.split("|"))
    mineral_classes = [m for m, c in mineral_counter.most_common() if c >= 1]
    if maps_path.exists():
        with open(maps_path, encoding="utf-8") as f:
            old_maps = json.load(f)
        lithology_classes = list(old_maps["lithology_classes"])
        for name in sorted(df["lithology"].unique().tolist()):
            if name not in lithology_classes:
                lithology_classes.append(name)
        mineral_classes = list(old_maps["mineral_classes"])
        for name, _c in mineral_counter.most_common():
            if name not in mineral_classes:
                mineral_classes.append(name)
        if old_maps.get("group_classes"):
            group_classes = list(old_maps["group_classes"])

    lithology_to_idx = {k: i for i, k in enumerate(lithology_classes)}
    group_to_idx = {k: i for i, k in enumerate(group_classes)}
    mineral_to_idx = {k: i for i, k in enumerate(mineral_classes)}

    df["lithology_id"] = df["lithology"].map(lithology_to_idx)
    df["group_id"] = df["group"].map(group_to_idx)

    index_path = OUT_DIR / "dataset_index.csv"
    df.drop(columns=["abs_path"]).to_csv(index_path, index=False, encoding="utf-8-sig")

    n_files = sum(len(list(folder.glob("*.jpg"))) for folder in IMAGE_DIRS.values())
    meta = {
        "n_images": int(len(df)),
        "n_slides": int(df["slide"].nunique()),
        "n_photos": int(df["photo_id"].nunique()),
        "n_lithology": len(lithology_classes),
        "n_minerals": len(mineral_classes),
        "split_images": df["split"].value_counts().to_dict(),
        "split_slides": df.drop_duplicates("slide")["split"].value_counts().to_dict(),
        "lithology_classes": lithology_classes,
        "group_classes": group_classes,
        "mineral_classes": mineral_classes,
        "mineral_slide_freq": dict(mineral_counter),
        "unmatched_images": int(n_files - len(df)),
    }
    with open(OUT_DIR / "label_maps.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "lithology_classes": lithology_classes,
                "group_classes": group_classes,
                "mineral_classes": mineral_classes,
                "lithology_to_idx": lithology_to_idx,
                "group_to_idx": group_to_idx,
                "mineral_to_idx": mineral_to_idx,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    with open(OUT_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"images={meta['n_images']} slides={meta['n_slides']} photos={meta['n_photos']}")
    print(f"lithology={meta['n_lithology']} minerals={meta['n_minerals']}")
    print("split images", meta["split_images"])
    print("split slides", meta["split_slides"])
    print("top minerals", mineral_counter.most_common(15))
    print("unmatched images", meta["unmatched_images"])
    print("wrote", index_path)


if __name__ == "__main__":
    random.seed(42)
    main()
