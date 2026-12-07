from pypdf import PdfReader

WINDOW = 160
OVERLAP = 32


def chunks(text: str, size: int = WINDOW, overlap: int = OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def extract_rows(source, filename: str, max_pages: int = 500):
    reader = PdfReader(source)
    if len(reader.pages) > max_pages:
        raise ValueError(f"PDF has {len(reader.pages)} pages; the limit is {max_pages}.")
    rows = []
    for page_number, page in enumerate(reader.pages, 1):
        for passage in chunks(page.extract_text() or ""):
            rows.append((filename, page_number, passage))
    return rows, len(reader.pages)