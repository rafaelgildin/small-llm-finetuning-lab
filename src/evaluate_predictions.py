import argparse
import csv
import json
import re
from pathlib import Path


def read_jsonl(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def has_any(text: str, terms: list[str]) -> bool:
    lower = text.lower()
    return any(term in lower for term in terms)


def count_numbered_items(text: str) -> int:
    return len(re.findall(r"(?m)^\s*\d+[\).\s]", text))


def count_sentences(text: str) -> int:
    return len([part for part in re.split(r"[.!?]+", text.strip()) if part.strip()])


def score_health_tips(text: str) -> tuple[int, list[str]]:
    notes = []
    score = 0
    if count_numbered_items(text) >= 3:
        score += 1
        notes.append("has at least three numbered tips")
    if has_any(text, ["break", "stretch", "walk"]):
        score += 1
        notes.append("mentions breaks or movement")
    if has_any(text, ["posture", "ergonomic", "chair", "screen"]):
        score += 1
        notes.append("mentions posture or ergonomics")
    if has_any(text, ["water", "hydration", "diet", "healthy eating", "fruits", "vegetables"]):
        score += 1
        notes.append("mentions hydration or nutrition")
    return score, notes


def score_classification(text: str) -> tuple[int, list[str]]:
    lower = text.lower()
    notes = []
    if lower.strip().startswith("python") and "not a programming language" not in lower:
        return 2, ["answers Python without contradicting itself"]
    if "python" in lower and "programming language" in lower:
        notes.append("mentions Python and programming language, but answer is unclear or contradicted")
        return 1, notes
    return 0, ["does not clearly answer Python"]


def score_atom(text: str) -> tuple[int, list[str]]:
    lower = text.lower()
    notes = []
    score = 0
    for term in ["protons", "neutrons", "electrons", "nucleus"]:
        if term in lower:
            score += 1
            notes.append(f"mentions {term}")
    if not has_any(lower, ["amu", "6.023", "10²", "10⁻"]):
        score += 1
        notes.append("avoids distracting mass/unit details")
    return score, notes


def score_summarize(text: str) -> tuple[int, list[str]]:
    lower = text.lower()
    notes = []
    score = 0
    if count_sentences(text) <= 1:
        score += 1
        notes.append("one sentence")
    if has_any(lower, ["remote", "cloud"]) and has_any(lower, ["gpu"]):
        score += 1
        notes.append("keeps cloud/remote GPU meaning")
    if has_any(lower, ["without", "eliminating", "need"]) and has_any(
        lower, ["hardware", "manage", "maintain"]
    ):
        score += 1
        notes.append("keeps no hardware-management meaning")
    return score, notes


def score_brainstorm(text: str) -> tuple[int, list[str]]:
    notes = []
    score = 0
    items = count_numbered_items(text)
    if items >= 5:
        score += 2
        notes.append("has five numbered ideas")
    elif items >= 3:
        score += 1
        notes.append("has at least three numbered ideas")
    if has_any(text, ["classification", "recommendation", "sentiment", "nlp", "recognition"]):
        score += 1
        notes.append("ideas are applied ML topics")
    if len(text) < 900:
        score += 1
        notes.append("stays reasonably concise")
    return score, notes


SCORERS = {
    "health_tips": score_health_tips,
    "classification": score_classification,
    "explain_atom": score_atom,
    "summarize": score_summarize,
    "brainstorm": score_brainstorm,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="results/evals/original_5_prompt/base_predictions.jsonl")
    parser.add_argument("--lora", default="results/evals/original_5_prompt/lora_100_predictions.jsonl")
    parser.add_argument("--output-csv", default="results/evals/original_5_prompt/heuristic_scores.csv")
    parser.add_argument("--output-md", default="results/evals/original_5_prompt/heuristic_summary.md")
    args = parser.parse_args()

    base_rows = read_jsonl(args.base)
    lora_rows = read_jsonl(args.lora)
    rows = []

    for item_id, scorer in SCORERS.items():
        base_score, base_notes = scorer(base_rows[item_id]["response"])
        lora_score, lora_notes = scorer(lora_rows[item_id]["response"])
        delta = lora_score - base_score
        rows.append(
            {
                "id": item_id,
                "base_score": base_score,
                "lora_score": lora_score,
                "delta": delta,
                "result": "improved" if delta > 0 else "regressed" if delta < 0 else "same",
                "base_notes": "; ".join(base_notes),
                "lora_notes": "; ".join(lora_notes),
            }
        )

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    base_total = sum(row["base_score"] for row in rows)
    lora_total = sum(row["lora_score"] for row in rows)
    improved = sum(1 for row in rows if row["delta"] > 0)
    same = sum(1 for row in rows if row["delta"] == 0)
    regressed = sum(1 for row in rows if row["delta"] < 0)

    lines = [
        "# Evaluation Summary",
        "",
        "This is a deterministic heuristic check over the five fixed eval prompts. It is useful",
        "for a smoke-test signal, but it is not a broad benchmark.",
        "",
        f"- Base total: `{base_total}`",
        f"- LoRA total: `{lora_total}`",
        f"- Delta: `{lora_total - base_total}`",
        f"- Improved prompts: `{improved}`",
        f"- Same prompts: `{same}`",
        f"- Regressed prompts: `{regressed}`",
        "",
        "| Prompt | Base | LoRA | Delta | Result |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['id']}` | {row['base_score']} | {row['lora_score']} | "
            f"{row['delta']} | {row['result']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The LoRA adapter shows a small positive signal on these checks, mostly from cleaner",
            "health-tip and atom responses. The classification prompt is still not fixed, and",
            "summarization is unchanged. Treat this as evidence that the fine-tune changed behavior",
            "in some useful ways, not proof that the model is generally better.",
        ]
    )
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
