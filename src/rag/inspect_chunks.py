import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

chunks_path = ROOT / "documents" / "extracted" / "chunks.json"
pages_path = ROOT / "documents" / "extracted" / "cleaned_pages.json"

with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

with open(pages_path, "r", encoding="utf-8") as f:
    pages = json.load(f)


def show_chunk(index):
    chunk = chunks[index]

    print("\n" + "=" * 80)
    print(f"CHUNK INDEX: {index}")
    print(f"CHUNK ID: {chunk.get('chunk_id')}")
    print(f"SOURCE: {chunk.get('source')}")
    print(f"PAGE: {chunk.get('page')}")
    print(f"CHARACTERS: {len(chunk.get('text', ''))}")
    print("-" * 80)
    print(chunk.get("text", ""))
    print("=" * 80)


# Inspect the first chunk, where a URL appeared split.
show_chunk(0)

# Inspect the final three chunks to check the possible word split.
for i in range(max(0, len(chunks) - 3), len(chunks)):
    show_chunk(i)


# Display the original cleaned page text for the final chunk.
last_chunk = chunks[-1]
last_source = last_chunk.get("source")
last_page = last_chunk.get("page")

print("\nORIGINAL CLEANED PAGE FOR THE LAST CHUNK")
print(f"SOURCE: {last_source} | PAGE: {last_page}")

for page in pages:
    if page.get("source") == last_source and page.get("page") == last_page:
        print("-" * 80)
        print(page.get("text", ""))
        print("-" * 80)
        break
else:
    print("Matching source page was not found.")