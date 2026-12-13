#!/usr/bin/env python3
"""按年报 input 原文检查重复、跨集合重叠及标签分布，不输出样本正文。"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def summarize(path):
    keys = set()
    labels = Counter()
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 无效") from exc
            text = item.get("input") if isinstance(item, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_no} input 必须是非空文本")
            keys.add(hashlib.sha256(text.encode("utf-8")).digest())
            label = str(item.get("output", "")).strip()
            labels[label if label in ("实质", "非实质") else "?"] += 1
    if not keys:
        raise ValueError(f"{path} 没有样本")
    return keys, labels


def check(directory):
    train = directory / "train.jsonl"
    holdout = directory
    # build_data_v2.py writes only train_v2.jsonl and reuses v1 holdouts.
    if (directory / "train_v2.jsonl").is_file():
        if train.exists():
            raise ValueError(f"{directory} 有两份训练文件，请分目录检查")
        train = directory / "train_v2.jsonl"
        holdout = directory.parent / "data"
    print(f"== {train} (val/test: {holdout})")
    splits = {}
    for name in ("train", "val", "test"):
        path = train if name == "train" else holdout / f"{name}.jsonl"
        keys, labels = summarize(path)
        splits[name] = keys
        n = sum(labels.values())
        print(f"  {name}: n={n} 集内重复={n - len(keys)} 标签={dict(labels)}")
    overlap = False
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        count = len(splits[a] & splits[b])
        print(f"  重叠 {a}∩{b}: {count}")
        overlap |= count > 0
    return overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--strict", action="store_true", help="跨集合有重叠时返回 1")
    args = parser.parse_args()
    overlap = False
    for directory in args.directories:
        try:
            overlap |= check(directory)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    return int(args.strict and overlap)


if __name__ == "__main__":
    raise SystemExit(main())
