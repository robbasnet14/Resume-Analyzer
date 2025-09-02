from io import BytesIO
from pdfminer.high_level import extract_text as pdf_extract_text
import docx
import chardet

def _try_decode_bytes(b: bytes) -> str:
    det = chardet.detect(b)
    enc = det.get("encoding") or "utf-8"
    try:
        return b.decode(enc, errors="ignore")
    except Exception:
        return b.decode("utf-8", errors="ignore")

def extract_text_from_upload(filename: str, data: bytes):
    fname = (filename or "").lower()
    if fname.endswith(".pdf"):
        text = pdf_extract_text(BytesIO(data)) or ""
        return text, "pdf"
    elif fname.endswith(".docx"):
        doc = docx.Document(BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs)
        return text, "docx"
    elif fname.endswith(".txt"):
        return _try_decode_bytes(data), "txt"
    else:
        return _try_decode_bytes(data), "unknown"
