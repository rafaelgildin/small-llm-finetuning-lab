import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from judge_predictions import DEFAULT_MODEL


CRITERION_WEIGHTS = {
    "correctness": 0.40,
    "instruction_following": 0.25,
    "semantic_similarity": 0.20,
    "format_compliance": 0.10,
    "conciseness": 0.05,
}

JUDGE_SCHEMA = {
    "name": "reference_prediction_judgment",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "correctness": {"type": "boolean"},
            "instruction_following": {"type": "boolean"},
            "semantic_similarity": {"type": "boolean"},
            "format_compliance": {"type": "boolean"},
            "conciseness": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": [
            "correctness",
            "instruction_following",
            "semantic_similarity",
            "format_compliance",
            "conciseness",
            "reason",
        ],
    },
}


def read_jsonl_by_id(path: str) -> dict[str, dict[str, Any]]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def ordered_matching_ids(
    references: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> list[str]:
    reference_ids = set(references)
    prediction_ids = set(predictions)
    if reference_ids != prediction_ids:
        missing_predictions = sorted(reference_ids - prediction_ids)
        extra_predictions = sorted(prediction_ids - reference_ids)
        raise ValueError(
            "Reference and prediction files must contain matching ids. "
            f"Missing predictions: {missing_predictions}; extra predictions: {extra_predictions}"
        )
    return sorted(reference_ids)


def calculate_score(judgment: dict[str, Any]) -> float:
    return sum(float(judgment[criterion]) * weight for criterion, weight in CRITERION_WEIGHTS.items())


def judge_one(
    client: OpenAI,
    model: str,
    reference: dict[str, Any],
    model_response: str,
    max_retries: int,
) -> dict[str, Any]:
    input_text = reference.get("input", "").strip()
    input_block = f"\nInput:\n{input_text}\n" if input_text else "\nInput: None\n"
    rubric = (
        "Evaluate the model response against the reference answer using boolean criteria.\n"
        "- correctness: true only if the response is materially correct for the task.\n"
        "- instruction_following: true only if it follows the requested task and constraints.\n"
        "- semantic_similarity: true if it captures the main meaning of the reference answer.\n"
        "- format_compliance: true if it uses the requested or implied format.\n"
        "- conciseness: true if it is not needlessly verbose for the instruction.\n"
        "Return JSON only."
    )
    system = (
        "You are an impartial evaluator for a small LLM fine-tuning lab. "
        "Use the reference answer as the expected target, but allow equivalent wording. "
        "Do not reward responses that are fluent but miss the requested meaning."
    )
    user = (
        f"Instruction:\n{reference['instruction']}\n"
        f"{input_block}\n"
        f"Reference output:\n{reference['reference_output']}\n\n"
        f"Model response:\n{model_response}\n\n"
        f"Rubric:\n{rubric}"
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required. Put it in .env or export it before running.")

    references = read_jsonl_by_id(args.references)
    predictions = read_jsonl_by_id(args.predictions)
    ids = ordered_matching_ids(references, predictions)

    client = OpenAI()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as handle:
        for item_id in ids:
            reference = references[item_id]
            prediction = predictions[item_id]
            judgment = judge_one(
                client=client,
                model=args.model,
                reference=reference,
                model_response=prediction["response"],
                max_retries=args.max_retries,
            )
            row = {
                "id": item_id,
                "model_label": args.model_label,
                "instruction": reference["instruction"],
                "input": reference.get("input", ""),
                "prompt": reference["prompt"],
                "reference_output": reference["reference_output"],
                "model_response": prediction["response"],
                **judgment,
                "score": calculate_score(judgment),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
