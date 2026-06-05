import fitz


def extract_file(file_path: str) -> str:
    doc = fitz.open(file_path)
    try:
        return "".join(page.get_text() for page in doc)
    finally:
        doc.close()
