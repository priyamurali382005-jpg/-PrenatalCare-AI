
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = PROJECT_ROOT / "documents" / "extracted" / "chunks.json"
OUTPUT_DIR = PROJECT_ROOT / "documents" / "extracted"

EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"
METADATA_PATH = OUTPUT_DIR / "embedding_metadata.json"

# Initial embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    # 1. Load chunks
    print("Loading text chunks...")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found.")

    texts = [chunk["text"] for chunk in chunks]

    if any(not text.strip() for text in texts):
        raise ValueError("Empty text found in chunks.")

    print(f"Total chunks: {len(chunks)}")

    # 2. Load embedding model
    print(f"Loading model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    # 3. Generate embeddings
    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    # 4. Validate embeddings
    print("\nValidating embeddings...")

    if embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not properly normalized.")

    # 5. Save embeddings
    np.save(EMBEDDINGS_PATH, embeddings)

    # 6. Save corresponding metadata
    metadata = [
        {
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page": chunk["page"]
        }
        for chunk in chunks
    ]

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\n========== EMBEDDING REPORT ==========")
    print(f"Chunks processed: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Minimum vector norm: {norms.min():.6f}")
    print(f"Maximum vector norm: {norms.max():.6f}")
    print(f"Embeddings saved: {EMBEDDINGS_PATH}")
    print(f"Metadata saved: {METADATA_PATH}")
    print("EMBEDDING GENERATION SUCCESSFUL.")


if __name__ == "__main__":
    main()
