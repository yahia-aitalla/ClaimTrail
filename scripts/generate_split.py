"""Generate a new experimental split from SciFact claims."""

import argparse

from collections import Counter
from pathlib import Path

from claimtrail.data.loader import (
    load_json,
    load_jsonl,
    save_json
)

from claimtrail.data.splitting import (
    build_split_manifest,
    split_claims,
    extract_claim_label
)


# Locate the project root independently of the
# current working directory.
ROOT_DIR = Path(__file__).resolve().parents[1]

CLAIMS_PATH = (
    ROOT_DIR / "data" / "raw" / "Scifact"
    / "claims_train.jsonl"
)


def main() -> None:

    # --------------------------------------------------------
    # 1. Define command-line arguments
    # --------------------------------------------------------

    parser = argparse.ArgumentParser(
        description="Generate group-aware experimental splits."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "configs" / "splitting.json",
        help="Path to the splitting configuration."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "configs" / "split_manifest_new.json",
        help="Path to the generated split manifest."
    )

    args = parser.parse_args()

    # Protect an existing experimental manifest.
    if args.output.exists():
        raise FileExistsError(
            f"Output already exists: {args.output}"
        )

    # --------------------------------------------------------
    # 2. Load raw claims and hyperparameters
    # --------------------------------------------------------

    claims = load_jsonl(CLAIMS_PATH)

    config = load_json(args.config)

    print(f"Loaded claims: {len(claims)}")

    print(
        "Similarity threshold:",
        config["grouping"]["similarity_threshold"]
    )

    print(
        "N-gram range:",
        config["tfidf"]["ngram_range"]
    )

    # --------------------------------------------------------
    # 3. Execute the splitting algorithm
    # --------------------------------------------------------

    print("\nComputing experimental splits...")

    manifest = build_split_manifest(
        claims,
        config
    )

    # --------------------------------------------------------
    # 4. Validate and apply the generated manifest
    # --------------------------------------------------------

    splits = split_claims(
        claims,
        manifest
    )

    n_groups = len({
        row["group_id"]
        for row in manifest["assignments"]
    })

    print(f"\nNumber of groups: {n_groups}")

    # --------------------------------------------------------
    # 5. Display split statistics
    # --------------------------------------------------------

    for split_name, split_data in splits.items():

        label_counts = Counter(
            extract_claim_label(claim["evidence"])
            for claim in split_data
        )

        print(f"\n{split_name.upper()}")
        print(f"Number of claims: {len(split_data)}")

        for label, count in sorted(label_counts.items()):

            percentage = 100 * count / len(split_data)

            print(
                f"  {label}: {count} ({percentage:.2f}%)"
            )

    # --------------------------------------------------------
    # 6. Save the new manifest
    # --------------------------------------------------------

    save_json(
        manifest,
        args.output
    )

    print(f"\nManifest saved to: {args.output}")


if __name__ == "__main__":
    main()