import argparse
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset


def build_prompt(row: dict[str, Any]) -> str:
    instruction = row["instruction"].strip()
    input_text = row.get("input", "").strip()
    if input_text:
        return f"{instruction}\n\nInput:\n{input_text}"
    return instruction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="yahma/alpaca-cleaned")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default="data/alpaca_reference_eval_100.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip", type=int, default=100)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset, split=args.split)
    dataset = dataset.shuffle(seed=args.seed).select(range(args.skip, args.skip + args.limit))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as handle:
        for index, row in enumerate(dataset, start=1):
            item = {
                "id": f"alpaca_eval_{index:04d}",
                "instruction": row["instruction"].strip(),
                "input": row.get("input", "").strip(),
                "prompt": build_prompt(row),
                "reference_output": row["output"].strip(),
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
