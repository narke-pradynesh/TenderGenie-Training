from pathlib import Path
import pymupdf

def render_pdf_to_images(pdf_path: str, output_dir: str):
    output_dir.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            image = page.get_pixmap(dpi=200) 
            output_path = output_dir / f"page_{page_number:03d}.png"
            image.save(output_path)

def main():
    tender_dir = Path("task5") / "tenders"
    pages_dir = Path("task5") / "pages"

    for pdf_file in tender_dir.rglob("*.pdf"):
        tender_name = pdf_file.stem
        output_dir = pages_dir / tender_name

        print(f"Rendering {pdf_file} to images in {output_dir}")
        render_pdf_to_images(pdf_file, output_dir)

if __name__ == "__main__":
    main()