
from pathlib import Path
import fitz

project_root = Path(__file__).resolve().parents[2]

pdf_path = project_root / "documents" / "raw" / "who_antenatal_care.pdf"
output_dir = project_root / "documents" / "extracted" / "who_page_inspection"

output_dir.mkdir(parents=True, exist_ok=True)

doc = fitz.open(pdf_path)

for page_number in [1, 2, 171, 172]:
    page = doc[page_number - 1]

    pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
    output_path = output_dir / f"who_page_{page_number}.png"

    pix.save(output_path)

    print(f"Rendered page {page_number}: {output_path}")

doc.close()
