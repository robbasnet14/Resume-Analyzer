
import re

def clean_text(s: str) -> str:
    if not s:
        return ""
    # Normalize whitespace and lowercase
    s = s.replace("\x00", " ")
    s = re.sub(r"\s+", " ", s, flags=re.S)
    return s.strip().lower()

def simple_tokenize(text: str):
    return re.findall(r"[a-zA-Z][a-zA-Z\+\.#-]*", text.lower())

def unique_preserve_order(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

# helper functions (optional – can stay empty for now)

