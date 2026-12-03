"""Build and apply reproducible group-aware experimental splits."""

import re
import unicodedata

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold


def extract_claim_label(evidence: dict) -> str:
    """
    Extract a claim-level label from its evidence annotations.
    """

    # Collect the distinct labels found in all evidence sets.
    labels = {
        evidence_set["label"]
        for evidence_sets in evidence.values()
        for evidence_set in evidence_sets
    }

    # No annotated evidence means Not Enough Information.
    if not labels:
        return "NEI"

    # All annotated evidence has the same label.
    if len(labels) == 1:
        return next(iter(labels))

    # Both supporting and contradicting evidence exist.
    return "MIXED"


def normalize_claim(
    text: str,
    unicode_form: str = "NFC",
    lowercase: bool = True
) -> str:
    """
    Normalize a claim for lexical similarity analysis.
    """

    # Standardize Unicode character representations.
    text = unicodedata.normalize(unicode_form, text)

    # Optionally convert uppercase letters to lowercase.
    if lowercase:
        text = text.lower()

    # Replace consecutive whitespace characters
    # with a single space.
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing whitespace.
    return text.strip()

def compute_claim_similarity(
    normalized_claims: list[str],
    analyzer: str = "char_wb",
    ngram_range: tuple[int, int] = (3, 5),
    norm: str = "l2"
) -> np.ndarray:
    """
    Compute pairwise TF-IDF cosine similarities between claims.
    """

    # Configure the TF-IDF text vectorizer.
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        lowercase=False,
        norm=norm
    )

    # Learn the vocabulary and IDF weights from the claims,
    # then convert each claim into a numerical vector.
    claim_vectors = vectorizer.fit_transform(
        normalized_claims
    )

    # Compute the cosine similarity between every pair
    # of claim vectors.
    similarity_matrix = cosine_similarity(claim_vectors)

    # Remove self-similarity because a claim must not
    # be compared with itself during group construction.
    np.fill_diagonal(similarity_matrix, 0.0)

    return similarity_matrix

def build_claim_groups(
    claim_ids: list[int],
    normalized_claims: list[str],
    similarity_matrix: np.ndarray,
    similarity_threshold: float = 0.70,
    excluded_pairs: list | None = None
) -> np.ndarray:
    """
    Group related claims using graph connected components.
    """

    if not 0 <= similarity_threshold <= 1:
        raise ValueError("Similarity threshold must be in [0, 1].")

    n_claims = len(claim_ids)

    # Initialize an empty graph.
    # Each row and column represents a claim.
    adjacency_matrix = np.zeros(
        (n_claims, n_claims),
        dtype=bool
    )

    # Normalize excluded pairs so that (10, 20)
    # and (20, 10) are treated identically.
    excluded_pairs = {
        tuple(sorted(map(int, pair)))
        for pair in (excluded_pairs or [])
    }

    # Identify all pairs above the similarity threshold.
    # The upper triangle avoids examining each pair twice.
    row_indices, col_indices = np.where(
        np.triu(
            similarity_matrix >= similarity_threshold,
            k=1
        )
    )

    # Connect claims whose similarity exceeds the threshold.
    for i, j in zip(row_indices, col_indices):

        pair = tuple(sorted([
            claim_ids[i],
            claim_ids[j]
        ]))

        # Skip manually rejected similarity pairs.
        if pair in excluded_pairs:
            continue

        # The graph is undirected.
        # If A is connected to B, B is connected to A.
        adjacency_matrix[i, j] = True
        adjacency_matrix[j, i] = True

    # --------------------------------------------------------
    # Always connect exact normalized duplicates
    # --------------------------------------------------------

    first_position = {}

    for i, text in enumerate(normalized_claims):

        if text in first_position:

            j = first_position[text]

            adjacency_matrix[i, j] = True
            adjacency_matrix[j, i] = True

        else:
            first_position[text] = i

    # Convert the dense adjacency matrix to a sparse graph.
    # Most claims are not connected, so most entries are zero.
    graph = csr_matrix(adjacency_matrix)

    # Identify connected components.
    # Every connected component becomes an indivisible group.
    n_groups, group_labels = connected_components(
        graph,
        directed=False,
        return_labels=True
    )

    return group_labels

def assign_folds(
    claims: list[str],
    labels: list[str],
    group_labels: np.ndarray,
    n_splits: int = 8,
    shuffle: bool = True,
    random_state: int = 42
) -> np.ndarray:
    """
    Assign complete groups to stratified folds.
    """

    # Configure the group-aware stratified splitter.
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None
    )

    # Initially, no claim has an assigned fold.
    # The value -1 represents an unassigned observation.
    fold_ids = np.full(
        len(claims),
        fill_value=-1,
        dtype=int
    )

    # Each iteration returns the indices of one fold.
    for fold_id, (_, fold_indices) in enumerate(
        splitter.split(
            X=claims,
            y=labels,
            groups=group_labels
        )
    ):

        # Assign the current fold ID to all its claims.
        fold_ids[fold_indices] = fold_id

    # Ensure that every claim has received a fold ID.
    if np.any(fold_ids < 0):
        raise ValueError("Some claims have no assigned fold.")

    return fold_ids

def build_split_manifest(
    claims: list[dict],
    config: dict
) -> dict:
    """
    Execute the complete group-aware splitting algorithm
    and return a reproducible split manifest.
    """

    # Extract claim identifiers, original texts and labels.
    claim_ids = [
        int(claim["id"])
        for claim in claims
    ]

    claim_texts = [
        claim["claim"]
        for claim in claims
    ]

    labels = [
        extract_claim_label(claim["evidence"])
        for claim in claims
    ]

    if len(set(claim_ids)) != len(claim_ids):
        raise ValueError("Duplicate claim IDs detected.")

    # Read the splitting parameters.
    split_config = config["splitting"]

    n_splits = split_config["n_splits"]

    validation_fold = split_config["validation_fold"]
    calibration_fold = split_config["calibration_fold"]

    # We need at least one fold for training, one for
    # validation and one for calibration.
    if n_splits < 3:
        raise ValueError("At least three folds are required.")

    if (
        validation_fold == calibration_fold
        or validation_fold not in range(n_splits)
        or calibration_fold not in range(n_splits)
    ):
        raise ValueError("Invalid validation/calibration folds.")

    # --------------------------------------------------------
    # 1. Normalize claim texts
    # --------------------------------------------------------

    normalized_claims = [
        normalize_claim(
            text,
            **config["normalization"]
        )
        for text in claim_texts
    ]

    # --------------------------------------------------------
    # 2. Compute TF-IDF cosine similarities
    # --------------------------------------------------------

    similarity_matrix = compute_claim_similarity(
        normalized_claims,
        analyzer=config["tfidf"]["analyzer"],
        ngram_range=tuple(config["tfidf"]["ngram_range"]),
        norm=config["tfidf"]["norm"]
    )

    # --------------------------------------------------------
    # 3. Construct groups using connected components
    # --------------------------------------------------------

    group_labels = build_claim_groups(
        claim_ids=claim_ids,
        normalized_claims=normalized_claims,
        similarity_matrix=similarity_matrix,
        **config["grouping"]
    )

    if len(np.unique(group_labels)) < n_splits:
        raise ValueError("Not enough groups for the requested folds.")

    # --------------------------------------------------------
    # 4. Assign groups to folds
    # --------------------------------------------------------

    fold_ids = assign_folds(
        claims=claim_texts,
        labels=labels,
        group_labels=group_labels,
        n_splits=n_splits,
        shuffle=split_config["shuffle"],
        random_state=split_config["random_state"]
    )

    # --------------------------------------------------------
    # 5. Convert fold IDs into experimental split names
    # --------------------------------------------------------

    split_names = np.select(
        [
            fold_ids == validation_fold,
            fold_ids == calibration_fold
        ],
        [
            "validation",
            "calibration"
        ],
        default="train"
    )

    # Ensure that every experimental split is non-empty.
    if set(split_names) != {
        "train", "validation", "calibration"
    }:
        raise ValueError("At least one split is empty.")

    # --------------------------------------------------------
    # 6. Record every claim assignment
    # --------------------------------------------------------

    assignments = []

    for claim_id, group_id, fold_id, split_name in zip(
        claim_ids,
        group_labels,
        fold_ids,
        split_names
    ):

        assignments.append({
            "claim_id": int(claim_id),
            "group_id": int(group_id),
            "fold_id": int(fold_id),
            "split": str(split_name)
        })

    # --------------------------------------------------------
    # 7. Store the configuration and computed assignments
    # --------------------------------------------------------

    manifest = {
        "dataset": "SciFact",
        "split_method": "StratifiedGroupKFold",
        "random_state": split_config["random_state"],
        "n_splits": n_splits,
        "grouping_method": "TF-IDF n-grams",
        "grouping_threshold": config["grouping"][
            "similarity_threshold"
        ],
        "excluded_pairs": config["grouping"][
            "excluded_pairs"
        ],
        "validation_fold": validation_fold,
        "calibration_fold": calibration_fold,
        "final_evaluation": "official_dev",

        # Save the complete configuration for reproducibility.
        "config": config,

        # Save the exact assignment of every claim.
        "assignments": assignments
    }

    return manifest

def split_claims(
    claims: list[dict],
    manifest: dict
) -> dict[str, list[dict]]:
    """
    Apply an existing split manifest to annotated claims.
    """

    # Associate each identifier with its original claim.
    claims_by_id = {
        int(claim["id"]): claim
        for claim in claims
    }

    if len(claims_by_id) != len(claims):
        raise ValueError("Duplicate claim IDs detected.")

    splits = {
        "train": [],
        "validation": [],
        "calibration": []
    }

    assigned_ids = set()
    group_to_split = {}

    # Read the assignments stored in the manifest.
    for assignment in manifest["assignments"]:

        claim_id = int(assignment["claim_id"])
        group_id = int(assignment["group_id"])
        split_name = assignment["split"]

        # Validate the assignment.
        if split_name not in splits:
            raise ValueError(f"Unknown split: {split_name}")

        if claim_id not in claims_by_id:
            raise ValueError(f"Unknown claim ID: {claim_id}")

        if claim_id in assigned_ids:
            raise ValueError(f"Duplicate assignment: {claim_id}")

        # Verify that a group never belongs to two splits.
        previous_split = group_to_split.setdefault(
            group_id, split_name
        )

        if previous_split != split_name:
            raise ValueError(
                f"Group {group_id} appears in multiple splits."
            )

        # Retrieve the complete original claim,
        # including evidence annotations.
        splits[split_name].append(claims_by_id[claim_id])

        assigned_ids.add(claim_id)

    # Ensure that no original claim was omitted.
    if assigned_ids != set(claims_by_id):
        raise ValueError("Some claims have not been assigned.")

    return splits