"""Score a round-8 JSON report against the hold-out manifest.

The lithology column is the teaching-slide name embedded in the file name.
Two orthographic variants are normalized before comparison:
the older spelling of sillimanite is read as the spelling used in
assets/label_maps.json, and the parenthetical gloss on bentonite is removed.
No other alias is applied.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

GROUP_NAMES = {
    "sedimentary": "\u6c89\u79ef\u5ca9",
    "igneous": "\u706b\u6210\u5ca9",
    "metamorphic": "\u53d8\u8d28\u5ca9",
}


def normalize_label(name: str) -> str:
    """Apply the two documented orthographic normalizations."""
    return name.replace("\uff08\u81a8\u6da6\u571f\uff09", "").replace("\u5915\u7ebf\u77f3", "\u77fd\u7ebf\u77f3")


def predicted_name(tile: dict) -> str:
    if tile.get("voted_lithology"):
        return tile["voted_lithology"]
    lithology = tile.get("lithology") or []
    if not lithology:
        return ""
    return lithology[0]["name"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score hold-out tiles against teaching-slide names.")
    parser.add_argument("manifest", type=Path, help="CSV with columns group, file, lithology.")
    parser.add_argument("report", type=Path, help="JSON written by python -m rocknet --output.")
    args = parser.parse_args()
    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8-sig", newline="")))
    report = json.loads(args.report.read_text(encoding="utf-8"))
    by_file = {tile["file"]: tile for tile in report["tiles"]}
    package = Path(__file__).resolve().parents[1]
    label_path = package / "assets" / "label_maps.json"
    vocabulary = set()
    if label_path.exists():
        vocabulary = set(json.loads(label_path.read_text(encoding="utf-8"))["lithology_classes"])

    lith_hit = lith_n = group_hit = group_n = 0
    in_vocab_hit = in_vocab_n = out_vocab_n = missing = 0
    for row in rows:
        tile = by_file.get(row["file"])
        if tile is None:
            missing += 1
            continue
        label = normalize_label(row["lithology"])
        pred = predicted_name(tile)
        lith_n += 1
        lith_hit += int(pred == label)
        if vocabulary and label in vocabulary:
            in_vocab_n += 1
            in_vocab_hit += int(pred == label)
        else:
            out_vocab_n += 1
        expected_group = GROUP_NAMES[row["group"]]
        group_n += 1
        group_hit += int(tile["group"]["name"] == expected_group)

    def percent(hit: int, total: int) -> str:
        if total == 0:
            return "n/a"
        return f"{100.0 * hit / total:.2f}% ({hit}/{total})"

    print(f"tiles in manifest: {len(rows)}")
    print(f"tiles missing from report: {missing}")
    print(f"lithology top-1 after vote: {percent(lith_hit, lith_n)}")
    print(f"lithology when the teaching name is in the 108-name head: {percent(in_vocab_hit, in_vocab_n)}")
    print(f"teaching names outside the 108-name head: {out_vocab_n}")
    print(f"genetic group: {percent(group_hit, group_n)}")


if __name__ == "__main__":
    main()
