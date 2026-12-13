"""Generate a portable, offline error explorer from the published 1.5B runs."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = {"r16": "2,400 × 1 轮", "e2": "2,400 × 2 轮", "big_e2": "6,400 × 2 轮"}


def collect(directory):
    examples = {}
    labels = {"FP": ("非实质", "实质"), "FN": ("实质", "非实质")}
    for run in RUNS:
        for kind, expected in labels.items():
            path = directory / f"errors_{run}_{kind}.jsonl"
            with path.open(encoding="utf-8") as f:
                for line, raw in enumerate(f, 1):
                    if not raw.strip():
                        continue
                    row = json.loads(raw)
                    idx = row["idx"]
                    if type(idx) is not int or (row["gold"], row["pred"]) != expected:
                        raise ValueError(f"{path.name}:{line} 样本编号或分类方向错误")
                    text = row["input"]
                    item = examples.setdefault(idx, {"id": idx, "kind": kind, "text": text, "runs": []})
                    if item["text"] != text or item["kind"] != kind or run in item["runs"]:
                        raise ValueError(f"{path.name}:{line} 样本 {idx} 重复或标注不一致")
                    item["runs"].append(run)
    return sorted(examples.values(), key=lambda item: item["id"])


def render(examples):
    data = json.dumps({"runs": RUNS, "items": examples}, ensure_ascii=False)
    return (HERE / "explorer.html").read_text(encoding="utf-8").replace(
        "/*DATA*/", data.replace("<", "\\u003c")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("errors.html"))
    args = parser.parse_args()
    if args.out.suffix.lower() != ".html":
        parser.error("请选择 .html 输出文件")
    examples = collect(HERE.parent / "results")
    args.out.write_text(render(examples), encoding="utf-8")
    print(f"{len(examples)} 条不同错例，浏览器打开 {args.out.resolve()}")
