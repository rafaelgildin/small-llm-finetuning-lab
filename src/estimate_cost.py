import argparse


HF_JOBS_COST_PER_HOUR = {
    "t4-small": 0.40,
    "t4-medium": 0.60,
    "a10g-small": 1.00,
    "a10g-large": 1.50,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", default="t4-small")
    parser.add_argument("--minutes", type=float, required=True)
    args = parser.parse_args()

    if args.hardware not in HF_JOBS_COST_PER_HOUR:
        raise SystemExit(f"Unknown hardware price: {args.hardware}")

    cost = HF_JOBS_COST_PER_HOUR[args.hardware] * args.minutes / 60
    print(f"{args.hardware}: {args.minutes:.1f} min -> ${cost:.2f}")


if __name__ == "__main__":
    main()

