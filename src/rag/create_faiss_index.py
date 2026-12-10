
import json
import numpy as np
import faiss
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDINGS_PATH = PROJECT_ROOT / "documents" / "extracted" / "embeddings.npy"
METADATA_PATH = PROJECT_ROOT / "documents" / "extracted" / "embedding_metadata.json"

INDEX_PATH = PROJECT_ROOT / "documents" / "extracted" / "faiss_index.bin"


def main():
    # 1. Load embeddings
    print("Loading embeddings...")

    embeddings = np.load(EMBEDDINGS_PATH)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # 2. Load metadata
    print("Loading metadata...")

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # 3. Validate inputs
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D matrix.")

    if len(embeddings) != len(metadata):
        raise ValueError("Embedding count and metadata count do not match.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5
    ):
        raise ValueError("Embeddings are not normalized.")

    # 4. Create FAISS index
    print("Creating FAISS index...")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # 5. Add embeddings
    index.add(embeddings)

    # 6. Verify index
    if index.ntotal != len(metadata):
        raise ValueError("FAISS index count does not match metadata.")

    # 7. Save index
    faiss.write_index(index, str(INDEX_PATH))

    # 8. Reload saved index and verify
    saved_index = faiss.read_index(str(INDEX_PATH))

    if saved_index.ntotal != len(metadata):
        raise ValueError("Saved FAISS index verification failed.")

    print("\n========== FAISS INDEX REPORT ==========")
    print(f"Embedding count: {len(embeddings)}")
    print(f"Vector dimensions: {dimension}")
    print(f"Index type: {type(index).__name__}")
    print(f"Indexed vectors: {index.ntotal}")
    print(f"Saved index: {INDEX_PATH}")
    print("FAISS INDEX CREATION SUCCESSFUL.")


if __name__ == "__main__":
    main()
