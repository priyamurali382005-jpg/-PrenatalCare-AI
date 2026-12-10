
import json
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = PROJECT_ROOT / "documents" / "extracted" / "chunks.json"

METADATA_PATH = (
    PROJECT_ROOT / "documents" / "extracted"
    / "embedding_metadata_biomedical.json"
)

INDEX_PATH = (
    PROJECT_ROOT / "documents" / "extracted"
    / "faiss_index_biomedical.bin"
)

QUESTIONS_PATH = (
    PROJECT_ROOT / "evaluation" / "rag"
    / "retrieval_questions.json"
)

MODEL_NAME = "pritamdeka/S-PubMedBert-MS-MARCO"

TOP_K = 5


def load_resources():

    print("Loading chunks...")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Loading biomedical metadata...")

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    print("Loading evaluation questions...")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        questions = json.load(file)

    print("Loading biomedical FAISS index...")

    index = faiss.read_index(str(INDEX_PATH))

    print("Loading biomedical embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    if len(chunks) != len(metadata) or index.ntotal != len(metadata):
        raise ValueError(
            "Chunks, biomedical metadata and FAISS index do not match."
        )

    for chunk, meta in zip(chunks, metadata):

        if (
            chunk["chunk_id"] != meta["chunk_id"]
            or chunk["source"] != meta["source"]
            or chunk["page"] != meta["page"]
        ):
            raise ValueError("Chunk and metadata order mismatch.")

    if index.d != model.get_embedding_dimension():
        raise ValueError("FAISS and model dimensions do not match.")

    if index.d != 768:
        raise ValueError("Unexpected biomedical embedding dimension.")

    return chunks, metadata, questions, index, model


def validate_questions(questions, chunks):

    if not questions:
        raise ValueError("No evaluation questions found.")

    available_pages = {
        (chunk["source"], chunk["page"])
        for chunk in chunks
    }

    required_fields = {
        "question",
        "expected_source",
        "expected_page"
    }

    for number, item in enumerate(questions, start=1):

        if not isinstance(item, dict):
            raise ValueError(
                f"Question {number} must be a JSON object."
            )

        if not required_fields.issubset(item):
            raise ValueError(
                f"Question {number} is missing required fields."
            )

        if (
            not isinstance(item["question"], str)
            or not item["question"].strip()
        ):
            raise ValueError(
                f"Question {number} is empty or invalid."
            )

        if (
            not isinstance(item["expected_source"], str)
            or not item["expected_source"].strip()
        ):
            raise ValueError(
                f"Question {number} has an invalid expected source."
            )

        expected_page = (
            item["expected_source"],
            item["expected_page"]
        )

        if expected_page not in available_pages:
            raise ValueError(
                f"Question {number} has an invalid expected source/page."
            )

    print(
        f"Evaluation question validation: PASSED "
        f"({len(questions)} questions)"
    )


def evaluate():

    chunks, metadata, questions, index, model = load_resources()

    validate_questions(questions, chunks)

    hit_rate_at_1 = 0
    hit_rate_at_3 = 0
    hit_rate_at_5 = 0

    reciprocal_ranks = []

    print("\n========== BIOMEDICAL RETRIEVAL EVALUATION ==========")

    for number, item in enumerate(questions, start=1):

        query = item["question"]
        expected_source = item["expected_source"]
        expected_page = item["expected_page"]

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        scores, indices = index.search(
            query_embedding,
            TOP_K
        )

        relevant_ranks = []

        print(f"\nQuestion {number}: {query}")

        for rank, (score, idx) in enumerate(
            zip(scores[0], indices[0]), start=1
        ):

            if idx == -1:
                continue

            result = metadata[idx]

            is_relevant = (
                result["source"] == expected_source
                and result["page"] == expected_page
            )

            if is_relevant:
                relevant_ranks.append(rank)

            print(
                f"  Rank {rank}: {result['source']} | "
                f"Page {result['page']} | Score {score:.4f}"
                f"{' | MATCH' if is_relevant else ''}"
            )

        if relevant_ranks:

            first_rank = min(relevant_ranks)

            if first_rank <= 1:
                hit_rate_at_1 += 1

            if first_rank <= 3:
                hit_rate_at_3 += 1

            if first_rank <= 5:
                hit_rate_at_5 += 1

            reciprocal_ranks.append(1 / first_rank)

        else:
            reciprocal_ranks.append(0)

    total = len(questions)

    print("\n========== BIOMEDICAL FINAL METRICS ==========")
    print(f"Total questions: {total}")
    print(f"Hit Rate@1: {hit_rate_at_1 / total:.2%}")
    print(f"Hit Rate@3: {hit_rate_at_3 / total:.2%}")
    print(f"Hit Rate@5: {hit_rate_at_5 / total:.2%}")
    print(f"MRR: {sum(reciprocal_ranks) / total:.4f}")


if __name__ == "__main__":
    evaluate()
