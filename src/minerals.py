"""Mineral name helpers for the teaching-table vocabulary."""
from __future__ import annotations

import re
from typing import Iterable

# 长名称优先匹配，避免“辉石”吃掉“透辉石”
CANONICAL_MINERALS: list[str] = [
    "多硅白云母",
    "钠铁闪石",
    "钙铁榴石",
    "钙铝榴石",
    "斜方辉石",
    "单斜辉石",
    "紫苏辉石",
    "霓辉石",
    "绿辉石",
    "钛辉石",
    "透辉石",
    "霓石",
    "硬绿泥石",
    "鲕绿泥石",
    "绿泥石",
    "绿帘石",
    "黝帘石",
    "矽线石",
    "红柱石",
    "蓝晶石",
    "十字石",
    "堇青石",
    "石榴子石",
    "石榴石",
    "斜长石",
    "钾长石",
    "碱性长石",
    "正长石",
    "透长石",
    "假白榴石",
    "白云母",
    "黑云母",
    "金云母",
    "绢云母",
    "云母",
    "角闪石",
    "阳起石",
    "透闪石",
    "蓝闪石",
    "橄榄石",
    "辉石",
    "石英",
    "方解石",
    "白云石",
    "菱铁矿",
    "方柱石",
    "硅灰石",
    "蛇纹石",
    "电气石",
    "方钠石",
    "黝方石",
    "霞石",
    "尖晶石",
    "磁铁矿",
    "钛铁矿",
    "赤铁矿",
    "金红石",
    "磷灰石",
    "锆石",
    "榍石",
    "萤石",
    "硬石膏",
    "石膏",
    "海绿石",
    "高岭石",
    "蒙脱石",
    "粘土矿物",
    "不透明矿物",
    "长石",
    "岩屑",
    "铝土矿",
    "磷灰石",
]

# 同义归并
NORMALIZE = {
    "石榴子石": "石榴石",
    "不透光矿物": "不透明矿物",
}

# 在匹配前展开的复合写法
EXPAND = {
    "二云母": "白云母和黑云母",
    "长英质": "石英和长石",
    "石膏-硬石膏": "石膏和硬石膏",
    "石膏－硬石膏": "石膏和硬石膏",
    "斑脱岩": "蒙脱石",
    "膨润土": "蒙脱石",
}

QFL_MAP = {
    "Q": "石英",
    "F": "长石",
    "L": "岩屑",
    "Lv": "岩屑",
    "Ls": "岩屑",
    "Lm": "岩屑",
    "Bi": "黑云母",
}

# 由岩性名称补充的常见矿物（当描述字段未写全时）
LITHOLOGY_MINERAL_HINTS: list[tuple[str, list[str]]] = [
    ("石灰岩", ["方解石"]),
    ("灰岩", ["方解石"]),
    ("白云岩", ["白云石"]),
    ("硅质岩", ["石英"]),
    ("硬石膏", ["硬石膏"]),
    ("磷块岩", ["磷灰石"]),
    ("赤铁矿", ["赤铁矿"]),
    ("铝土矿", ["铝土矿"]),
    ("高岭石", ["高岭石"]),
    ("菱铁矿", ["菱铁矿"]),
    ("斑脱岩", ["蒙脱石"]),
    ("海绿石", ["海绿石"]),
    ("蛇纹岩", ["蛇纹石"]),
    ("云英岩", ["石英", "白云母"]),
    ("大理岩", ["方解石"]),
]


def _clean_text(text: str) -> str:
    t = str(text)
    t = t.replace("\n", "，").replace("\r", "，")
    t = re.sub(r"\d+\s*\+\s*[A-Z]+\d+:[A-Z]+\d+", "", t)  # Excel 公式残留 50+F18:G21
    t = t.replace("＞", ">").replace("＜", "<")
    t = t.replace("；", "，").replace(";", "，").replace("、", "，")
    for src, dst in EXPAND.items():
        t = t.replace(src, dst)
    # 百分号后若直接跟下一个矿物名，才切开；保留「33%方解石」一体
    t = re.sub(r"(%+)(?=[\u4e00-\u9fffA-Za-z]+(?:约)?\d)", r"\1，", t)
    t = re.sub(r"(%+)(?![0-9\u4e00-\u9fffA-Za-z%])", r"\1，", t)
    t = re.sub(r"\s+", "", t)
    return t


def _extract_qfl(text: str) -> set[str]:
    found: set[str] = set()
    for token, mineral in sorted(QFL_MAP.items(), key=lambda x: -len(x[0])):
        if re.search(rf"(?<![A-Za-z]){token}(?![A-Za-z])", text):
            found.add(mineral)
    return found


def extract_mineral_contents(texts: Iterable[str]) -> dict[str, float]:
    """从鉴定描述中抽取矿物体积含量（0–1）。百分数以信息表为准并归一化。"""
    merged = "，".join(_clean_text(t) for t in texts if t and str(t).strip())
    if not merged:
        return {}

    parts = [p for p in re.split(r"[，,]+", merged) if p]
    contents: dict[str, float] = {}

    def add_frac(name: str, frac: float) -> None:
        name = NORMALIZE.get(name, name)
        if not name or frac <= 0:
            return
        contents[name] = contents.get(name, 0.0) + float(frac)

    for raw in parts:
        p = raw.strip()
        if not p or p in ("无", "不适用"):
            continue
        p = p.replace(">", "")
        m = re.match(r"^(?:约)?(\d+(?:\.\d+)?)%+([\u4e00-\u9fffA-Za-z·\-和与]+)$", p)
        if not m:
            m = re.match(r"^([\u4e00-\u9fffA-Za-z·\-和与]+?)(?:约)?(\d+(?:\.\d+)?)%*$", p)
            if m and m.group(2):
                names, num = m.group(1), float(m.group(2))
            else:
                continue
        else:
            num, names = float(m.group(1)), m.group(2)
        if num > 1.5:
            frac = num / 100.0
        else:
            frac = num
        names = names.strip(" ，,、;；:：()（）")
        pieces = [x for x in re.split(r"[和与及]", names) if x]
        if not pieces:
            continue
        share = frac / len(pieces)
        for piece in pieces:
            found = extract_minerals([piece])
            if not found and piece in CANONICAL_MINERALS:
                found = [piece]
            if not found:
                continue
            each = share / len(found)
            for n in found:
                add_frac(n, each)

    if contents:
        total = sum(contents.values())
        if total > 1.05:
            contents = {k: v / total for k, v in contents.items()}
        return {k: round(v, 4) for k, v in contents.items() if v >= 0.005}

    rel = re.search(
        r"(?<![A-Za-z])([QFL])\s*>\s*([QFL])(?:\s*>\s*([QFL]))?(?![A-Za-z])",
        merged,
    )
    if rel:
        weights = [0.5, 0.32, 0.18] if rel.group(3) else [0.62, 0.38]
        for tok, w in zip([g for g in rel.groups() if g], weights):
            add_frac(QFL_MAP[tok], w)
        return {k: round(v, 4) for k, v in contents.items()}
    return {}


def extract_minerals(texts: Iterable[str]) -> list[str]:
    """从若干描述字段中抽取规范化矿物名称（去重、保序）。"""
    merged = "，".join(_clean_text(t) for t in texts if t and str(t).strip())
    if not merged:
        return []

    found: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        name = NORMALIZE.get(name, name)
        if name and name not in seen:
            seen.add(name)
            found.append(name)

    for token in _extract_qfl(merged):
        add(token)

    remaining = merged
    for mineral in sorted(set(CANONICAL_MINERALS), key=len, reverse=True):
        if mineral in remaining:
            add(mineral)
            remaining = remaining.replace(mineral, "，")

    return found


def minerals_from_lithology(lithology: str) -> list[str]:
    extra = extract_minerals([lithology])
    for key, mins in LITHOLOGY_MINERAL_HINTS:
        if key in (lithology or ""):
            extra.extend(mins)
    # 去重保序
    seen: set[str] = set()
    out: list[str] = []
    for m in extra:
        m = NORMALIZE.get(m, m)
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out
