import re
from typing import Optional

# Wikipedia tail sections that are usually not useful for RAG retrieval/answering
STOP_HEADERS_FA = {
    "جستارهای وابسته",
    "پانویس",
    "منابع",
    "پیوند به بیرون",
}

# Common Arabic-to-Persian character normalization map
_AR2FA_MAP = str.maketrans({
    "ك": "ک",
    "ي": "ی",
    "ى": "ی",
    "ئ": "ی",
    "ؤ": "و",
    "ة": "ه",
    "ۀ": "ه",
    "أ": "ا",
    "إ": "ا",
    "ٱ": "ا",
})

# Regex patterns for whitespace cleanup
_RE_MULTISPACE = re.compile(r"[ \t]+")
_RE_MULTI_NEWLINES = re.compile(r"\n{3,}")
_RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([،؛:!.؟])")  # remove spaces before punctuation
_RE_SPACE_AROUND_NEWLINE = re.compile(r"[ \t]*\n[ \t]*")  # trim spaces around newlines


def cut_wikipedia_tail_fa(text: str, stop_headers: Optional[set] = None) -> str:
    """
    Remove Wikipedia tail sections (e.g., references/external links) from Persian articles.

    Strategy:
      - Scan line by line.
      - If a line equals one of the stop headers, cut everything after it.

    Args:
        text: Raw article text.
        stop_headers: Optional custom set of stop headers.

    Returns:
        Text with tail sections removed.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    stop_headers = stop_headers or STOP_HEADERS_FA

    lines = text.splitlines()
    kept_lines = []
    for line in lines:
        if line.strip() in stop_headers:
            break
        kept_lines.append(line)

    return "\n".join(kept_lines).strip()


def normalize_persian_text(text: str) -> str:
    """
    Apply light Persian text normalization safe for RAG.

    What this does:
      - Normalize common Arabic characters to Persian equivalents.
      - Normalize whitespace (multiple spaces/newlines).
      - Remove spaces before punctuation.
      - Keep ZWNJ (\\u200c) as-is (it is valid in Persian).

    Args:
        text: Input text.

    Returns:
        Normalized text.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1) Character normalization (Arabic -> Persian)
    text = text.translate(_AR2FA_MAP)

    # 2) Normalize newline spacing
    text = _RE_SPACE_AROUND_NEWLINE.sub("\n", text)
    text = _RE_MULTI_NEWLINES.sub("\n\n", text)

    # 3) Normalize multiple spaces/tabs
    text = _RE_MULTISPACE.sub(" ", text)

    # 4) Remove spaces before punctuation (Persian + common punctuation)
    text = _RE_SPACE_BEFORE_PUNCT.sub(r"\1", text)

    return text.strip()


def clean_wikipedia_fa_for_rag(text: str) -> str:
    """
    End-to-end cleaning for Persian Wikipedia text for RAG.

    Pipeline:
      1) Cut tail sections (references/external links/etc.).
      2) Apply light normalization.

    Args:
        text: Raw or semi-cleaned Wikipedia article text.

    Returns:
        Cleaned text suitable for chunking + embedding.
    """
    text = cut_wikipedia_tail_fa(text)
    text = normalize_persian_text(text)
    return text
