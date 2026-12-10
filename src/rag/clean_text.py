
from pathlib import Path
import json
import re
import unicodedata

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "documents" / "extracted" / "extracted_pages.json"
OUTPUT_DIR = PROJECT_ROOT / "documents" / "extracted"
OUTPUT_FILE = OUTPUT_DIR / "cleaned_pages.json"




def clean_text(text):
    """Apply conservative cleaning without changing medical meaning."""

    # Normalize Unicode characters.
    text = unicodedata.normalize("NFKC", text)

    # Remove soft hyphen characters.
    text = text.replace("\u00ad", "")

    # Collapse repeated whitespace and line breaks.
    text = re.sub(r"\s+", " ", text)

    # Repair whitespace immediately after URL schemes.
    text = re.sub(r"(https?://)\s+", r"\1", text)

    # Repair the verified Creative Commons URL split.
    text = re.sub(
        r"(creativecommons\.org/licenses/by/)\s+(4\.0/)",
        r"\1\2",
        text
    )

    return text.strip()




def main():
    if not INPUT_FILE.exists():
        print(f"Input file not found: {INPUT_FILE}")
        return

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        pages = json.load(file)

    cleaned_pages = []

    for page in pages:
        cleaned_record = {
            "source": page["source"],
            "page": page["page"],
            "text": clean_text(page["text"])
        }

        cleaned_pages.append(cleaned_record)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(cleaned_pages, file, ensure_ascii=False, indent=2)

    total_chars = sum(len(p["text"]) for p in cleaned_pages)
    empty_pages = sum(not p["text"] for p in cleaned_pages)

    print("Text cleaning completed.")
    print("Total page records:", len(cleaned_pages))
    print("Total characters after cleaning:", total_chars)
    print("Empty pages retained:", empty_pages)
    print("Output saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
