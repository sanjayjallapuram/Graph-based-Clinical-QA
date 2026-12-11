from pathlib import Path
import json
import pymupdf as fitz

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
IMAGE_DIR = OUTPUT_DIR / "page_images"


def extract_pdf(pdf_path):
    pdf_path = Path(pdf_path)
    records = []

    with fitz.open(pdf_path) as doc:
        for index, page in enumerate(doc):
            page_number = index + 1
            text = page.get_text("text", sort=True).strip()

            IMAGE_DIR.mkdir(parents=True, exist_ok=True)
            image_path = IMAGE_DIR / f"{pdf_path.stem}_page_{page_number}.png"

            pix = page.get_pixmap(
                matrix=fitz.Matrix(2, 2),
                alpha=False
            )
            pix.save(image_path)

            records.append({
                "source_file": pdf_path.name,
                "page": page_number,
                "text": text,
                "page_image": str(image_path),
                "text_char_count": len(text)
            })

    return records


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDFs found in data/raw/")
        return

    all_pages = []

    for pdf in pdf_files:
        pages = extract_pdf(pdf)
        all_pages.extend(pages)

        print(f"\nProcessed: {pdf.name}")
        for page in pages:
            print(
                f"Page {page['page']}: "
                f"{page['text_char_count']} characters"
            )

    output_file = OUTPUT_DIR / "pages.json"

    output_file.write_text(
        json.dumps(all_pages, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nExtraction complete: {output_file}")


if __name__ == "__main__":
    main()