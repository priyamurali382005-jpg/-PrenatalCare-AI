
import json
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = PROJECT_ROOT / "documents" / "extracted" / "chunks.json"
OUTPUT_DIR = PROJECT_ROOT / "documents" / "extracted"

MODEL_NAME = "pritamdeka/S-PubMedBert-MS-MARCO"


def main():
    print("Loading chunks...")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found.")

    texts = [chunk["text"] for chunk in chunks]

    print(f"Total chunks: {len(texts)}")
    print("Loading biomedical embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Generating biomedical embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid values found in embeddings.")

    dimensions = embeddings.shape[1]

    print("Embedding shape:", embeddings.shape)
    print("Embedding dimensions:", dimensions)

    norms = np.linalg.norm(embeddings, axis=1)

    print("Minimum vector norm:", norms.min())
    print("Maximum vector norm:", norms.max())

    metadata = [
        {
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page": chunk["page"]
        }
        for chunk in chunks
    ]

    embeddings_path = OUTPUT_DIR / "embeddings_biomedical.npy"
    metadata_path = OUTPUT_DIR / "embedding_metadata_biomedical.json"
    index_path = OUTPUT_DIR / "faiss_index_biomedical.bin"

    print("Creating separate biomedical FAISS index...")

    index = faiss.IndexFlatIP(dimensions)
    index.add(embeddings)

    faiss.write_index(index, str(index_path))

    np.save(embeddings_path, embeddings)

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    loaded_index = faiss.read_index(str(index_path))

    if loaded_index.ntotal != len(chunks):
        raise ValueError("FAISS index verification failed.")

    print("\n========== BIOMEDICAL INDEX RESULTS ==========")
    print("Chunks processed:", len(chunks))
    print("Embedding dimensions:", dimensions)
    print("Indexed vectors:", loaded_index.ntotal)
    print("Biomedical embeddings saved.")
    print("Biomedical metadata saved.")
    print("Biomedical FAISS index saved.")
    print("BIOMEDICAL INDEX CREATION SUCCESSFUL.")


if __name__ == "__main__":
    main()
