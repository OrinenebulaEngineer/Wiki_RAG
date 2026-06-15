from typing import List, Dict, Optional
from dataclasses import dataclass
import numpy as np
import math
import os
import pandas as pd
from tqdm import tqdm
from typing import Any, Optional, Dict, List
from pathlib import Path
from datetime import date, datetime

@dataclass
class Chunk:
    """A semantic chunk with text and metadata."""
    text: str
    meta: Dict

def _safe_str(x: Any) -> str:
    """Convert NaN/None/non-string values into a safe string."""
    if x is None:
        return ""
    # Handle NaN floats (common from pandas)
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x)


import logging
logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

log = logging.getLogger(__name__).info
def paragraph_chunking(
    text: str,
    max_words: int = 250,
    min_words: int = 80,
    short_doc_words: Optional[int] = 200,
    meta: Optional[Dict] = None,
) -> List[Chunk]:
    
    """
    Perform semantic chunking by merging adjacent paragraphs
    whose embedding similarity exceeds a threshold.

    Algorithm:
      1) Split text into paragraphs.
      2) Iterate paragraph-by-paragraph.
      3) Merge with previous paragraph if cosine similarity >= threshold.
      4) Flush chunk when similarity drops or size limit is reached.

    Args:
        text: Full document text.
        paragraph_embeddings: Precomputed embeddings for each paragraph
                              (shape: [num_paragraphs, dim]).
        similarity_threshold: Cosine similarity threshold for merging.
        max_words: Upper bound on chunk size.
        min_words: Minimum size to keep a chunk.
        meta: Optional metadata attached to each chunk.

    Returns:
        List of semantic chunks.
    """

    text = _safe_str(text).strip()
    if not text:
        return []

    total_words = len(text.split())

    # ✅ RULE: short documents are NOT chunked
    if short_doc_words and total_words <= short_doc_words:
        return [
            Chunk(
                text=text,
                meta={**(meta or {}), "chunk_id": 0}
            )
        ]

    # --- normal semantic chunking ---
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]


    chunks: List[Chunk] = []
    current_buffer: List[str] = []
    heading_buffer: List[str] = []
    base_meta = meta or {}

    def flush():
        nonlocal current_buffer
        if not current_buffer:
            return

        words = " ".join(current_buffer).split()

        # HARD CAP: never exceed max_words
        for i in range(0, len(words), max_words):
            part = words[i:i + max_words]
            if len(part) >= min_words:
                chunks.append(
                    Chunk(
                        text=" ".join(part),
                        meta=dict(base_meta)
                    )
                )
        current_buffer = []

    for i, paragraph in enumerate(paragraphs):
        pw = len(paragraph.split())

        # treat very short paragraphs as headings
        if pw < min_words:
            heading_buffer.append(paragraph)
            continue

        if heading_buffer:
            paragraph = " ".join(heading_buffer) + " " + paragraph
            heading_buffer = []

        if not current_buffer:
            current_buffer.append(paragraph)
            continue

        
        # buffer_wc = len(" ".join(current_buffer).split())
        # paragraph_wc = len(paragraph.split())

        
        flush()
        current_buffer.append(paragraph)

    if heading_buffer and current_buffer:
        current_buffer[-1] += " " + " ".join(heading_buffer)

    flush()

    for idx, c in enumerate(chunks):
        c.meta["chunk_id"] = idx
        c.meta["title"] = base_meta.get("title", "")
        c.meta["doc_id"] = base_meta.get("id", "")

    df_chunks = pd.DataFrame([{"chunk_id": c.meta["chunk_id"], "text": c.text} for c in chunks])
    # log(f"Created {len(chunks)} chunks from {len(paragraphs)} paragraphs (total words: {total_words})")
    
    
    
    
    # df_chunks.to_csv(str(output_file), encoding="utf-8", mode="a", index=False)

    return chunks

