import argparse
import json
from pathlib import Path
from typing import Any


CRITERIA = [
    "correctness",
    "instruction_following",
    "semantic_similarity",
    "format_compliance",
    "conciseness",
]


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summarize_model(path: str) -> dict[str, Any]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"{path} does not contain any judge rows")

    label = rows[0]["model_label"]
    labels = {row["model_label"] for row in rows}
    if labels != {label}:
        raise ValueError(f"{path} contains multiple model labels: {sorted(labels)}")

    summary = {
        "model_label": label,
        "rows": len(rows),
        "average_score": sum(row["score"] for row in rows) / len(rows),
    }
    for criterion in CRITERIA:
        summary[f"{criterion}_rate"] = sum(bool(row[criterion]) for row in rows) / len(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--lora", required=True)
    parser.add_argument("--qlora", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model_summaries = [
        summarize_model(args.base),
        summarize_model(args.lora),
        summarize_model(args.qlora),
    ]
    base_score = model_summaries[0]["average_score"]
    for summary in model_summaries:
        summary["score_delta_vs_base"] = summary["average_score"] - base_score

    output = {
        "models": {summary["model_label"]: summary for summary in model_summaries},
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
