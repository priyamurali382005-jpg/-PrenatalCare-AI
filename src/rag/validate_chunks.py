
from pathlib import Path
import json
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = PROJECT_ROOT / "documents" / "extracted" / "chunks.json"
PAGES_FILE = PROJECT_ROOT / "documents" / "extracted" / "cleaned_pages.json"

CHUNK_SIZE = 1200

with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

with open(PAGES_FILE, "r", encoding="utf-8") as f:
    pages = json.load(f)

# Build a lookup for the original cleaned page text.
page_lookup = {
    (page["source"], page["page"]): page["text"]
    for page in pages
}

errors = []
warnings = []

# Basic checks.
chunk_ids = [chunk["chunk_id"] for chunk in chunks]

if len(chunk_ids) != len(set(chunk_ids)):
    errors.append("Duplicate chunk IDs found.")

if len(chunk_ids) != len(set(chunk_ids)):
    pass

if any(not chunk.get("text", "").strip() for chunk in chunks):
    errors.append("Empty chunks found.")

if any(len(chunk["text"]) > CHUNK_SIZE for chunk in chunks):
    errors.append("Chunks exceeding 1200 characters found.")

if any(
    not chunk.get("source") or not chunk.get("page")
    for chunk in chunks
):
    errors.append("Missing source or page metadata found.")

# Group chunks by their source document and page.
grouped = defaultdict(list)

for chunk in chunks:
    grouped[(chunk["source"], chunk["page"])].append(chunk)

boundary_errors = 0
gap_errors = 0
checked_groups = 0

for key, page_chunks in grouped.items():
    source, page_number = key
    original_text = page_lookup.get(key)

    if original_text is None:
        errors.append(f"Original page missing: {key}")
        continue

    checked_groups += 1

    previous_start = -1
    previous_end = -1

    for chunk in page_chunks:
        chunk_text = chunk["text"]

        # Locate this chunk in its original page.
        position = original_text.find(chunk_text, previous_start + 1)

        if position == -1:
            warnings.append(
                f"Could not locate chunk {chunk['chunk_id']} in original page."
            )
            continue

        end_position = position + len(chunk_text)

        # Check whether a chunk starts inside a word.
        if (
            position > 0
            and original_text[position - 1].isalnum()
            and original_text[position].isalnum()
        ):
            boundary_errors += 1
            warnings.append(
                f"Chunk {chunk['chunk_id']} starts inside a word."
            )

        # Check whether a chunk ends inside a word.
        if (
            end_position < len(original_text)
            and original_text[end_position - 1].isalnum()
            and original_text[end_position].isalnum()
        ):
            boundary_errors += 1
            warnings.append(
                f"Chunk {chunk['chunk_id']} ends inside a word."
            )

        # Check whether consecutive chunks leave a gap.
        if previous_end != -1 and position > previous_end:
            gap_errors += 1
            warnings.append(
                f"Possible text gap before chunk {chunk['chunk_id']}."
            )

        previous_start = position
        previous_end = end_position

print("\n========== CHUNK VALIDATION REPORT ==========")

print("Total chunks:", len(chunks))
print("Unique chunk IDs:", len(set(chunk_ids)))
print("Empty chunks:", sum(not c["text"].strip() for c in chunks))
print("Maximum chunk length:", max(len(c["text"]) for c in chunks))
print("Minimum chunk length:", min(len(c["text"]) for c in chunks))
print("Average chunk length:", round(
    sum(len(c["text"]) for c in chunks) / len(chunks), 2
))
print("Chunks exceeding limit:", sum(
    len(c["text"]) > CHUNK_SIZE for c in chunks
))

print("\nPage groups checked:", checked_groups)
print("Word-boundary errors:", boundary_errors)
print("Possible text gaps:", gap_errors)

print("\nErrors:", len(errors))
for error in errors:
    print("ERROR:", error)

print("\nWarnings:", len(warnings))
for warning in warnings[:20]:
    print("WARNING:", warning)

if len(warnings) > 20:
    print("Additional warnings omitted.")

if not errors and boundary_errors == 0 and gap_errors == 0:
    print("\nBASIC VALIDATION PASSED.")
else:
    print("\nVALIDATION NEEDS REVIEW.")
