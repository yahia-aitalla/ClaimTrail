"""Generate the processed SciFact dataset for ClaimTrail."""

from pathlib import Path

from claimtrail.data.loader import (
    load_jsonl,
    load_json,
    save_json
)

from claimtrail.data.preprocessing import (
    build_retrieval_corpus,
    build_queries
)

from claimtrail.data.qrels import build_qrels

from claimtrail.data.splitting import split_claims


# ============================================================
# Project paths
# ============================================================

# __file__ represents the location of this Python script.
# parents[1] moves two levels upward to the project root.
#
# sci_verif/scripts/prepare_data.py
#            -> sci_verif/

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "data" / "raw" / "Scifact"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

MANIFEST_PATH = ROOT_DIR / "configs" / "split_manifest.json"


def main() -> None:
    """
    Execute the complete data preparation pipeline.
    """

    # --------------------------------------------------------
    # 1. Load the original SciFact dataset
    # --------------------------------------------------------

    print("Loading raw SciFact data...")

    corpus = load_jsonl(RAW_DIR / "corpus.jsonl")

    claims_train = load_jsonl(RAW_DIR / "claims_train.jsonl")

    claims_dev = load_jsonl(RAW_DIR / "claims_dev.jsonl")

    claims_test = load_jsonl(RAW_DIR / "claims_test.jsonl")


    # --------------------------------------------------------
    # 2. Load the fixed experimental split
    # --------------------------------------------------------

    print("Applying experimental split...")

    # Load our previously calculated experimental protocol.
    manifest = load_json(MANIFEST_PATH)

    # Distribute the 809 original training claims into
    # train, validation, and calibration datasets.
    claim_splits = split_claims(claims_train, manifest)

    # Add the official development and test datasets.
    # These datasets are not modified by our internal split.
    claim_splits["official_dev"] = claims_dev
    claim_splits["official_test"] = claims_test


    # --------------------------------------------------------
    # 3. Build the retrieval corpus
    # --------------------------------------------------------

    print("Building retrieval corpus...")

    # Combine the title and abstract of every document.
    # The entire corpus is available to all retrievers.
    retrieval_corpus = build_retrieval_corpus(corpus)


    # --------------------------------------------------------
    # 4. Build the queries and relevance judgments
    # --------------------------------------------------------

    print("Building queries and relevance judgments...")

    queries_by_split = {}
    qrels_by_split = {}

    for split_name, claims in claim_splits.items():

        # Extract only the claim IDs and claim texts.
        queries_by_split[split_name] = build_queries(claims)

        # The official test annotations are not public.
        # Therefore, we cannot construct Qrels for this split.
        if split_name != "official_test":

            qrels_by_split[split_name] = build_qrels(claims)


    # --------------------------------------------------------
    # 5. Validate the generated datasets
    # --------------------------------------------------------

    print("Validating processed data...")

    if len(retrieval_corpus) != len(corpus):
        raise ValueError("Corpus size mismatch.")

    for split_name, qrels in qrels_by_split.items():

        # Queries and Qrels must refer to the same claims.
        if set(queries_by_split[split_name]) != set(qrels):
            raise ValueError(
                f"Query/Qrel mismatch in {split_name}"
            )

        # Every annotated document must exist in the corpus.
        for relevant_docs in qrels.values():

            for doc_id in relevant_docs:

                if doc_id not in retrieval_corpus:
                    raise ValueError(
                        f"Unknown document ID: {doc_id}"
                    )


    # --------------------------------------------------------
    # 6. Save the processed datasets
    # --------------------------------------------------------

    print("Saving processed data...")

    save_json(
        retrieval_corpus,
        PROCESSED_DIR / "corpus.json"
    )

    save_json(
        queries_by_split,
        PROCESSED_DIR / "queries.json"
    )

    save_json(
        qrels_by_split,
        PROCESSED_DIR / "qrels.json"
    )

    save_json(
        manifest,
        PROCESSED_DIR / "split_manifest.json"
    )


    # --------------------------------------------------------
    # 7. Display a final summary
    # --------------------------------------------------------

    print("\nData preparation summary")
    print("-" * 40)

    print(f"Corpus documents: {len(retrieval_corpus)}")

    for split_name, queries in queries_by_split.items():

        print(f"{split_name}: {len(queries)} queries")

    print("-" * 40)

    print("Data preparation completed successfully.")


# Execute main() only when this file is run directly.
# Importing this script from another Python file will not
# automatically launch the data preparation pipeline.
if __name__ == "__main__":
    main()