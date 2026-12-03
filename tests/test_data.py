"""Unit tests for the ClaimTrail data preparation pipeline."""

import numpy as np
import pytest

from claimtrail.data.loader import (
    load_json,
    save_json
)

from claimtrail.data.preprocessing import (
    build_document_text,
    build_retrieval_corpus,
    build_queries
)

from claimtrail.data.qrels import build_qrels

from claimtrail.data.splitting import (
    normalize_claim,
    build_claim_groups,
    split_claims
)

def test_json_roundtrip(tmp_path):
    """
    Verify that saved JSON data can be loaded
    without changing its content.
    """

    # Create a small example dataset.
    original_data = {
        "name": "ClaimTrail",
        "values": [1, 2, 3]
    }

    # Pytest creates a temporary directory for this test.
    file_path = tmp_path / "example.json"

    # Save the data to disk.
    save_json(original_data, file_path)

    # Load the saved data.
    loaded_data = load_json(file_path)

    # Both dictionaries must be identical.
    assert loaded_data == original_data


def test_build_document_text():
    """
    Verify that the title and abstract are
    correctly combined into a single text.
    """

    document = {
        "doc_id": 10,
        "title": "  Vitamin D  ",
        "abstract": [
            "First sentence.",
            "Second sentence."
        ]
    }

    # Define the result that the function should return.
    expected = (
        "Vitamin D\nFirst sentence. Second sentence."
    )

    # Execute the function.
    result = build_document_text(document)

    # Compare the actual and expected outputs.
    assert result == expected

def test_build_retrieval_corpus():
    """
    Verify that every document ID is associated
    with the correct document text.
    """

    documents = [
        {
            "doc_id": 10,
            "title": "Document A",
            "abstract": ["Sentence A."]
        },
        {
            "doc_id": 20,
            "title": "Document B",
            "abstract": ["Sentence B."]
        }
    ]

    expected = {
        10: "Document A\nSentence A.",
        20: "Document B\nSentence B."
    }

    result = build_retrieval_corpus(documents)

    assert result == expected

def test_build_queries():
    """
    Verify that queries contain only claim IDs
    and claim texts, without evidence annotations.
    """

    claims = [
        {
            "id": 1,
            "claim": "Vitamin D reduces infection risk.",
            "evidence": {
                "10": [
                    {
                        "sentences": [0],
                        "label": "SUPPORT"
                    }
                ]
            }
        }
    ]

    # Evidence annotations must not appear
    # in the retrieval queries.
    expected = {
        1: "Vitamin D reduces infection risk."
    }

    result = build_queries(claims)

    assert result == expected

def test_build_qrels():
    """
    Verify that supporting and contradicting documents
    are both considered relevant for retrieval.
    """

    claims = [
        {
            "id": 1,
            "claim": "Claim A",
            "evidence": {
                "10": [
                    {
                        "sentences": [2],
                        "label": "SUPPORT"
                    }
                ],
                "20": [
                    {
                        "sentences": [3],
                        "label": "CONTRADICT"
                    }
                ]
            },
            "cited_doc_ids": [10, 20, 30]
        },
        {
            "id": 2,
            "claim": "Claim B",
            "evidence": {}
        }
    ]

    expected = {
        1: {
            10: 1,
            20: 1
        },
        2: {}
    }

    result = build_qrels(claims)

    assert result == expected

def test_build_claim_groups():
    """
    Verify that indirectly connected claims belong
    to the same connected component.
    """

    claim_ids = [10, 20, 30, 40]

    normalized_claims = [
        "claim a",
        "claim b",
        "claim c",
        "claim d"
    ]

    # Artificial similarity matrix with known values.
    similarity_matrix = np.array([
        [0.00, 0.90, 0.40, 0.10],
        [0.90, 0.00, 0.85, 0.20],
        [0.40, 0.85, 0.00, 0.15],
        [0.10, 0.20, 0.15, 0.00]
    ])

    # Build groups using a similarity threshold of 0.70.
    groups = build_claim_groups(
        claim_ids=claim_ids,
        normalized_claims=normalized_claims,
        similarity_matrix=similarity_matrix,
        similarity_threshold=0.70
    )

    # Claims A, B and C must belong to the same group.
    assert groups[0] == groups[1]
    assert groups[1] == groups[2]

    # Claim D must belong to a different group.
    assert groups[3] != groups[0]

    # Exactly two groups must be created.
    assert len(set(groups)) == 2

def test_split_claims_rejects_group_leakage():
    """
    Verify that the splitting function rejects a manifest
    that assigns the same group to different splits.
    """

    claims = [
        {"id": 10, "claim": "Claim A"},
        {"id": 20, "claim": "Claim B"}
    ]

    # This manifest is intentionally incorrect.
    # Both claims belong to group 0, but they are
    # assigned to different experimental splits.
    manifest = {
        "assignments": [
            {
                "claim_id": 10,
                "group_id": 0,
                "split": "train"
            },
            {
                "claim_id": 20,
                "group_id": 0,
                "split": "validation"
            }
        ]
    }

    # The function must raise a ValueError.
    # If it accepts the invalid manifest, the test fails.
    with pytest.raises(ValueError, match="multiple splits"):
        split_claims(claims, manifest)

