import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer-state", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.trainer_state, "r", encoding="utf-8") as handle:
        state = json.load(handle)

    rows = state.get("log_history", [])
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "log_history.csv", index=False)

    loss_df = df[df["loss"].notna()] if "loss" in df else pd.DataFrame()
    if loss_df.empty:
        raise SystemExit("No training loss found in trainer_state.json")

    plt.figure(figsize=(8, 4.5))
    plt.plot(loss_df["step"], loss_df["loss"], marker="o")
    plt.title("Training Loss")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=160)


if __name__ == "__main__":
    main()

