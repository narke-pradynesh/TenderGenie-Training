from pathlib import Path
from typing import TextIO
import json
import pymupdf

def check_text_presence(page: pymupdf.Page) -> bool:
    text = page.get_text("text")
    return bool(text.strip())

def extract_content_from_pdf(pdf_path: Path, output:TextIO):
    try:
        with pymupdf.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                dimension = page.rect

                record = {
                    "file": pdf_path.name,
                    "page": page_number,
                    "width": dimension.width,
                    "height": dimension.height,
                    "has_text_layer": check_text_presence(page),
                }
                output.write(json.dumps(record) + "\n")

    except Exception as e:
        print(f"Error processing {pdf_path}: {e}")


def create_inventory(input_file: Path, output_file:Path):
    with output_file.open("w", encoding="utf-8") as output:
        for pdf_path in sorted(input_file.glob("*.pdf")):
            print(f"Processing {pdf_path.name}...")
            extract_content_from_pdf(pdf_path, output)

def main():
    input_file = Path("task1/inputs/input_pdfs")
    output_file = Path("task1/outputs/output_inventory.jsonl")
    create_inventory(input_file, output_file)

if __name__ == "__main__":
    main()