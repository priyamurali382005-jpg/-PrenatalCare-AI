
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "documents" / "extracted" / "cleaned_pages.json"
OUTPUT_FILE = PROJECT_ROOT / "documents" / "extracted" / "chunks.json"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def split_text(text):
    """Split text into overlapping chunks without starting inside a word."""

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        # Prefer a sentence boundary near the chunk end.
        if end < len(text):
            boundary = text.rfind(". ", start, end)

            # If no suitable sentence boundary exists, use a word boundary.
            if boundary == -1 or boundary <= start + CHUNK_SIZE // 2:
                boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Calculate the next starting position using the overlap.
        next_start = max(start + 1, end - CHUNK_OVERLAP)

        # Move backwards if the position falls inside a word.
        while (
            next_start > start
            and next_start < len(text)
            and text[next_start].isalnum()
            and text[next_start - 1].isalnum()
        ):
            next_start -= 1

        start = next_start

    return chunks


def main():
    if not INPUT_FILE.exists():
        print("Cleaned input file not found:", INPUT_FILE)
        return

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        pages = json.load(file)

    all_chunks = []
    chunk_id = 1

    for page in pages:
        text = page["text"]

        if not text.strip():
            continue

        page_chunks = split_text(text)

        for chunk in page_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "source": page["source"],
                "page": page["page"],
                "text": chunk
            })

            chunk_id += 1

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(all_chunks, file, ensure_ascii=False, indent=2)

    print("Chunking completed.")
    print("Pages processed:", len(pages))
    print("Empty pages skipped:", sum(not p["text"].strip() for p in pages))
    print("Total chunks generated:", len(all_chunks))
    print("Chunk size:", CHUNK_SIZE)
    print("Chunk overlap:", CHUNK_OVERLAP)
    print("Output saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
