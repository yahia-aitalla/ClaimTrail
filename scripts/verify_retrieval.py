import argparse
import json
from pathlib import Path


def read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def compare_rankings(name: str, expected: dict, actual: dict) -> bool:
    if set(expected) != set(actual):
        raise ValueError(f"Query ID mismatch for {name}.")
    mismatches = [q for q in expected if expected[q] != actual[q]]
    print(f"{name}: {len(expected) - len(mismatches)}/{len(expected)} identical rankings")
    if mismatches:
        print("First mismatched claims:", mismatches[:10])
    return not mismatches


def main():
    parser = argparse.ArgumentParser(description="Compare modular runs with saved notebook runs.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--split", choices=["validation", "beir"], default="validation")
    args = parser.parse_args()
    directory = args.root / "artifacts/retrieval/evaluation"
    actual = read_json(directory / "modular" / args.split / "rankings.json")
    if args.split == "beir":
        expected = read_json(directory / "beir_scifact/test_rankings.json")
    else:
        expected = {"Hybrid-BM25-BGE": read_json(directory / "validation_candidates.json")}
    passed = [compare_rankings(name, ranking, actual[name])
              for name, ranking in expected.items()]
    if not all(passed):
        raise SystemExit("Regression detected. Inspect ties, versions, device and cached vectors.")
    print("Ranking regression validation: PASS")


if __name__ == "__main__":
    main()
