
import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = PROJECT_ROOT / "documents" / "extracted" / "chunks.json"
INDEX_PATH = PROJECT_ROOT / "documents" / "extracted" / "faiss_index.bin"
METADATA_PATH = PROJECT_ROOT / "documents" / "extracted" / "embedding_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


def load_resources():
    print("Loading chunks...")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Loading metadata...")

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    print("Loading FAISS index...")
    index = faiss.read_index(str(INDEX_PATH))

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    # Verify that all files have matching records
    if len(chunks) != len(metadata) or index.ntotal != len(metadata):
        raise ValueError("Chunks, metadata and FAISS index are inconsistent.")

    # Verify metadata order against the original chunks
    for chunk, meta in zip(chunks, metadata):
        if (
            chunk["chunk_id"] != meta["chunk_id"]
            or chunk["source"] != meta["source"]
            or chunk["page"] != meta["page"]
        ):
            raise ValueError("Chunk and metadata order mismatch.")

    return chunks, metadata, index, model


def retrieve(query, chunks, metadata, index, model):
    if not query.strip():
        raise ValueError("Please enter a valid question.")

    # Convert the question into an embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    # Search FAISS
    scores, indices = index.search(query_embedding, TOP_K)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        results.append({
            "similarity_score": float(score),
            "chunk_id": metadata[idx]["chunk_id"],
            "source": metadata[idx]["source"],
            "page": metadata[idx]["page"],
            "text": chunks[idx]["text"]
        })

    return results


def main():
    chunks, metadata, index, model = load_resources()

    print("\n========== PRENATALCARE AI ==========")
    print("Semantic Retrieval")
    print("Type 'exit' to stop.\n")

    while True:
        query = input("Enter your question: ").strip()

        if query.lower() == "exit":
            print("Exiting retrieval system.")
            break

        try:
            results = retrieve(query, chunks, metadata, index, model)

            print("\n========== RETRIEVED RESULTS ==========")

            for rank, result in enumerate(results, start=1):
                print(f"\nRank: {rank}")
                print(f"Similarity score: {result['similarity_score']:.4f}")
                print(f"Chunk ID: {result['chunk_id']}")
                print(f"Source: {result['source']}")
                print(f"Page: {result['page']}")
                print(f"Text: {result['text']}")
                print("-" * 70)

        except Exception as error:
            print(f"Retrieval error: {error}")


if __name__ == "__main__":
    main()
