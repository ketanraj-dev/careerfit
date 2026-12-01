"""In-memory TXT, PDF and DOCX parsing with explicit limits and no OCR claim."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import unicodedata

MAX_BYTES = 5 * 1024 * 1024
MAX_TEXT = 50000


def parse_resume(filename: str, content: bytes) -> str:
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Upload a non-empty file of at most 5 MB.")
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".txt":
            text = content.decode("utf-8-sig")
        elif suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("Password-protected PDFs are not supported.")
            if len(reader.pages) > 20:
                raise ValueError("Please upload a resume of at most 20 pages.")
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif suffix == ".docx":
            from docx import Document
            with ZipFile(BytesIO(content)) as archive:
                if sum(item.file_size for item in archive.infolist()) > 20 * 1024 * 1024:
                    raise ValueError("The expanded DOCX exceeds the 20 MB limit.")
            doc = Document(BytesIO(content))
            text = "\n".join([p.text for p in doc.paragraphs] + [c.text for t in doc.tables for row in t.rows for c in row.cells])
        else:
            raise ValueError("Supported formats are PDF, DOCX, and UTF-8 TXT.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not read this file. Try an unencrypted PDF, DOCX, or UTF-8 TXT.") from exc
    text = unicodedata.normalize("NFKC", text).strip()
    if len(text) < 40:
        raise ValueError("Too little text was found. Scanned PDFs need OCR before uploading; you can also paste the text.")
    if len(text) > MAX_TEXT:
        raise ValueError("The extracted resume exceeds 50,000 characters.")
    return text
