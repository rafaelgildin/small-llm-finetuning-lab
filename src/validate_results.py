import argparse
import json
from pathlib import Path


def count_jsonl(path: str) -> tuple[int, set[str]]:
    ids = set()
    count = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            ids.add(row["id"])
            count += 1
    return count, ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    expected_count = None
    expected_ids = None
    failures = []

    for file_path in args.files:
        if not Path(file_path).exists():
            failures.append(f"{file_path}: missing")
            continue
        count, ids = count_jsonl(file_path)
        if expected_count is None:
            expected_count = count
            expected_ids = ids
        elif count != expected_count or ids != expected_ids:
            failures.append(f"{file_path}: count={count}, ids_match={ids == expected_ids}")
        print(f"{file_path}: {count} rows")

    if failures:
        raise SystemExit("Mismatched prediction files: " + "; ".join(failures))


if __name__ == "__main__":
    main()
