import numpy as np
import pandas as pd
from time import perf_counter

def compute_retrieval_metrics(
    ranked_doc_ids: list[int],
    relevant_doc_ids: set[int],
    k: int
) -> dict[str, float]:
    """
    Evaluate a ranked list of retrieved documents
    against the annotated relevant documents.

    Metrics:
        - Recall@K
        - Precision@K
        - Reciprocal Rank@K
        - nDCG@K
    """

    if k <= 0:
        raise ValueError("K must be strictly positive.")

    # Queries without annotated relevant documents
    # cannot be evaluated using standard Recall@K.
    if not relevant_doc_ids:
        raise ValueError("No annotated relevant documents.")

    # Keep only the first K retrieved documents.
    top_k = ranked_doc_ids[:k]

    # A document should not appear twice in a ranking.
    if len(top_k) != len(set(top_k)):
        raise ValueError("Duplicate retrieved document IDs.")

    # Convert the ranking into binary relevance values.
    # Example:
    # Documents: [342, 105, 208]
    # Relevance: [0, 1, 1]
    relevance = np.array([
        int(doc_id in relevant_doc_ids)
        for doc_id in top_k
    ])

    # Count how many relevant documents were retrieved.
    n_hits = relevance.sum()


    # --------------------------------------------------------
    # 1. Recall@K
    # --------------------------------------------------------

    recall = n_hits / len(relevant_doc_ids)


    # --------------------------------------------------------
    # 2. Precision@K
    # --------------------------------------------------------

    precision = n_hits / k


    # --------------------------------------------------------
    # 3. Reciprocal Rank@K
    # --------------------------------------------------------

    # Find the positions of all relevant documents.
    # NumPy positions start at zero.
    relevant_positions = np.flatnonzero(relevance)

    if len(relevant_positions) > 0:

        # Convert the first relevant position into a rank.
        first_rank = relevant_positions[0] + 1

        reciprocal_rank = 1 / first_rank

    else:

        reciprocal_rank = 0.0


    # --------------------------------------------------------
    # 4. nDCG@K
    # --------------------------------------------------------

    # Create the ranking positions: 1, 2, ..., K.
    ranks = np.arange(1, len(top_k) + 1)

    # Relevant documents appearing later receive
    # a smaller contribution to the final score.
    dcg = np.sum(
        relevance / np.log2(ranks + 1)
    )

    # Construct the ideal ranking.
    # All relevant documents should appear first.
    ideal_length = min(k, len(relevant_doc_ids))

    ideal_ranks = np.arange(1, ideal_length + 1)

    idcg = np.sum(
        1 / np.log2(ideal_ranks + 1)
    )

    ndcg = dcg / idcg


    # Return the four computed metrics.
    return {
        "recall": float(recall),
        "precision": float(precision),
        "reciprocal_rank": float(reciprocal_rank),
        "ndcg": float(ndcg)
    }

def evaluate_retrieval(
    retrieval_results: dict[int, list[int]],
    qrels: dict[int, dict[int, int]],
    k_values: tuple[int, ...] = (1, 3, 5, 10)
) -> pd.DataFrame:
    """
    Evaluate a retrieval system across multiple queries
    and several retrieval depths.

    Each evaluable query receives the same weight.
    """

    # Store the metrics computed for each claim.
    records = []

    # Iterate over the annotated queries.
    for claim_id, relevant_docs in qrels.items():

        # Convert positive relevance judgments into a set.
        relevant_doc_ids = {
            doc_id
            for doc_id, relevance in relevant_docs.items()
            if relevance > 0
        }

        # Skip claims without annotated relevant documents.
        # These claims will still be used later for NLI.
        if not relevant_doc_ids:
            continue

        # Retrieve the ranking produced for this claim.
        # Missing predictions should raise an error rather
        # than silently disappear from the evaluation.
        ranked_doc_ids = retrieval_results[claim_id]

        # Evaluate the same ranking at different values of K.
        for k in k_values:

            metrics = compute_retrieval_metrics(
                ranked_doc_ids=ranked_doc_ids,
                relevant_doc_ids=relevant_doc_ids,
                k=k
            )

            records.append({
                "claim_id": claim_id,
                "K": k,
                **metrics
            })

    if not records:
        raise ValueError("No evaluable queries.")

    # Convert individual results into a DataFrame.
    df_results = pd.DataFrame(records)

    # Compute the mean of each metric over the queries.
    # The mean Reciprocal Rank corresponds to MRR.
    summary = (
        df_results
        .groupby("K")[
            [
                "recall",
                "precision",
                "reciprocal_rank",
                "ndcg"
            ]
        ]
        .mean()
        .rename(columns={
            "reciprocal_rank": "MRR"
        })
    )

    return summary

def run_retrieval(
    search_function,
    queries: dict[int, str],
    top_k: int = 30
) -> tuple[dict[int, list[int]], pd.DataFrame]:
    """
    Run a retrieval method on a collection of queries.

    Returns:
        - Ranked document IDs for every query.
        - Query-level retrieval latency and diagnostics.
    """

    # Store document rankings for subsequent evaluation.
    retrieval_results = {}

    # Store additional information about each search.
    records = []

    # Process every validation query independently.
    for claim_id, query in queries.items():

        # Record the time immediately before the search.
        start_time = perf_counter()

        # Execute the retrieval method.
        # The result contains document IDs and scores.
        results = search_function(
            query,
            top_k=top_k
        )

        # Measure elapsed search time in milliseconds.
        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        # Keep only document IDs for metric computation.
        ranked_doc_ids = [
            doc_id
            for doc_id, score in results
        ]

        # Store the ranked documents for this claim.
        retrieval_results[claim_id] = ranked_doc_ids

        # Store useful diagnostic information.
        records.append({
            "claim_id": claim_id,

            "query": query,

            "latency_ms": latency_ms,

            "n_retrieved_docs": len(results),

            "top_score": (
                results[0][1]
                if results else np.nan
            )
        })

    return retrieval_results, pd.DataFrame(records)
