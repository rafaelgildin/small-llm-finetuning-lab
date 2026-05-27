import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


DEFAULT_MODEL = "gpt-4.1-nano-2025-04-14"

JUDGE_SCHEMA = {
    "name": "prediction_judgment",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "winner": {"type": "string", "enum": ["base", "candidate", "tie"]},
            "base_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "candidate_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "reason": {"type": "string"},
        },
        "required": ["winner", "base_score", "candidate_score", "reason"],
    },
}


def read_jsonl(path: str) -> dict[str, dict[str, Any]]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def shared_ids(base_rows: dict[str, dict[str, Any]], candidate_rows: dict[str, dict[str, Any]]) -> list[str]:
    base_ids = set(base_rows)
    candidate_ids = set(candidate_rows)
    if base_ids != candidate_ids:
        missing_candidate = sorted(base_ids - candidate_ids)
        missing_base = sorted(candidate_ids - base_ids)
        raise ValueError(
            "Prediction files must contain matching ids. "
            f"Missing from candidate: {missing_candidate}; missing from base: {missing_base}"
        )
    return sorted(base_ids)


def judge_one(
    client: OpenAI,
    model: str,
    prompt: str,
    base_response: str,
    candidate_response: str,
    max_retries: int,
) -> dict[str, Any]:
    system = (
        "You are an impartial evaluator for a small LLM fine-tuning lab. "
        "Judge which response better follows the user's prompt. Prefer factual correctness, "
        "instruction following, concision when requested, and useful specificity. "
        "Do not favor the candidate unless it is actually better."
    )
    user = (
        "Return JSON only.\n\n"
        f"Prompt:\n{prompt}\n\n"
        f"Base response:\n{base_response}\n\n"
        f"Candidate response:\n{candidate_response}"
    )

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0,
                response_format={"type": "json_schema", "json_schema": JUDGE_SCHEMA},
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("OpenAI response did not include message content")
            return json.loads(content)
        except Exception:
            if attempt >= max_retries:
                raise
            time.sleep(2**attempt)

    raise RuntimeError("unreachable")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "winner",
                "base_score",
                "candidate_score",
                "score_delta",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: list[dict[str, Any]], base_label: str, candidate_label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_base = sum(row["base_score"] for row in rows)
    total_candidate = sum(row["candidate_score"] for row in rows)
    wins = {
        "base": sum(1 for row in rows if row["winner"] == "base"),
        "candidate": sum(1 for row in rows if row["winner"] == "candidate"),
        "tie": sum(1 for row in rows if row["winner"] == "tie"),
    }
    lines = [
        "# LLM Judge Summary",
        "",
        f"Base: `{base_label}`",
        f"Candidate: `{candidate_label}`",
        "",
        f"- Prompt count: `{len(rows)}`",
        f"- Base total score: `{total_base}`",
        f"- Candidate total score: `{total_candidate}`",
        f"- Score delta: `{total_candidate - total_base}`",
        f"- Base wins: `{wins['base']}`",
        f"- Candidate wins: `{wins['candidate']}`",
        f"- Ties: `{wins['tie']}`",
        "",
        "| Prompt | Winner | Base | Candidate | Delta |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['id']}` | {row['winner']} | {row['base_score']} | "
            f"{row['candidate_score']} | {row['score_delta']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="results/evals/original_5_prompt/base_predictions.jsonl")
    parser.add_argument("--candidate", default="results/evals/original_5_prompt/lora_100_predictions.jsonl")
    parser.add_argument("--output-jsonl", default="results/evals/original_5_prompt/judge_lora_100.jsonl")
    parser.add_argument("--output-csv", default="results/evals/original_5_prompt/judge_lora_100.csv")
    parser.add_argument("--output-md", default="results/evals/original_5_prompt/judge_lora_100.md")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-label", default="base")
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required. Put it in .env or export it before running.")

    base_rows = read_jsonl(args.base)
    candidate_rows = read_jsonl(args.candidate)
    ids = shared_ids(base_rows, candidate_rows)

    client = OpenAI()
    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    with open(output_jsonl, "w", encoding="utf-8") as handle:
        for item_id in ids:
            base = base_rows[item_id]
            candidate = candidate_rows[item_id]
            judgment = judge_one(
                client=client,
                model=args.model,
                prompt=base["prompt"],
                base_response=base["response"],
                candidate_response=candidate["response"],
                max_retries=args.max_retries,
            )
            row = {
                "id": item_id,
                "prompt": base["prompt"],
                "base_response": base["response"],
                "candidate_response": candidate["response"],
                **judgment,
                "score_delta": judgment["candidate_score"] - judgment["base_score"],
            }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_rows = [
        {
            "id": row["id"],
            "winner": row["winner"],
            "base_score": row["base_score"],
            "candidate_score": row["candidate_score"],
            "score_delta": row["score_delta"],
            "reason": row["reason"],
        }
        for row in rows
    ]
    write_csv(Path(args.output_csv), csv_rows)
    write_summary(Path(args.output_md), csv_rows, args.base_label, args.candidate_label)


if __name__ == "__main__":
    main()
