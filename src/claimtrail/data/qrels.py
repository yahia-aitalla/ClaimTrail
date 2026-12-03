"""Build document-level relevance judgments from SciFact."""


def build_qrels(
    claims: list[dict]
) -> dict[int, dict[int, int]]:
    """
    Extract document-level relevance judgments from
    annotated scientific claims.

    A document is considered relevant if it contains
    at least one annotated evidence sentence.
    """

    # Initialize the dictionary of relevance judgments.
    qrels = {}

    # Process each claim independently.
    for claim in claims:

        claim_id = int(claim["id"])

        # This dictionary will contain the relevant
        # documents associated with the current claim.
        relevant_docs = {}

        # Iterate over documents containing annotated evidence.
        for doc_id, evidence_sets in claim["evidence"].items():

            # Check whether at least one evidence set
            # contains one or more annotated sentences.
            has_evidence = any(
                evidence_set["sentences"]
                for evidence_set in evidence_sets
            )

            # Assign binary relevance to documents
            # containing annotated scientific evidence.
            if has_evidence:

                relevant_docs[int(doc_id)] = 1

        # Claims without annotated evidence are associated
        # with an empty dictionary.
        qrels[claim_id] = relevant_docs

    return qrels