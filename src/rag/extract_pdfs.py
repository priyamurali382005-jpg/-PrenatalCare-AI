
from pathlib import Path
import json
from pypdf import PdfReader

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "documents" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "documents" / "extracted"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf(pdf_path):
    """Extract text page by page while preserving source metadata."""

    reader = PdfReader(pdf_path)
    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        extracted_pages.append({
            "source": pdf_path.name,
            "page": page_number,
            "text": text.strip()
        })

    return extracted_pages


def main():
    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {RAW_DIR}")
        return

    all_documents = []

    for pdf_path in pdf_files:
        try:
            pages = extract_pdf(pdf_path)
            all_documents.extend(pages)

            total_chars = sum(len(item["text"]) for item in pages)
            empty_pages = sum(not item["text"] for item in pages)

            print(f"\nFile: {pdf_path.name}")
            print(f"Pages extracted: {len(pages)}")
            print(f"Characters extracted: {total_chars}")
            print(f"Pages with no extractable text: {empty_pages}")

        except Exception as error:
            print(f"\nERROR processing {pdf_path.name}: {error}")

    output_file = OUTPUT_DIR / "extracted_pages.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(all_documents, file, ensure_ascii=False, indent=2)

    print("\nExtraction completed.")
    print(f"Total pages processed: {len(all_documents)}")
    print(f"Output saved to: {output_file}")


if __name__ == "__main__":
    main()
