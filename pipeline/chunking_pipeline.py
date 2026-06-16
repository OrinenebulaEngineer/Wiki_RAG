from datetime import datetime

from datasets import load_dataset, load_from_disk
from pathlib import Path
import logging


from dataclasses import dataclass
import numpy as np

import pandas as pd
from tqdm import tqdm

from src.download import download_dataset
from src.simple_chunking import paragraph_chunking
from src.preprocessing import clean_wikipedia_fa_for_rag

logging.basicConfig(level=logging.INFO)

def chunking_pipeline():
    hf_dataset = download_dataset(
            "wikimedia/wikipedia",
            "20231101.fa",
            split="train[:1%]",
        ) 
    df_fa = hf_dataset.to_pandas()

    df_fa["cleaned_text"] = df_fa["text"].apply(clean_wikipedia_fa_for_rag)

    chunks = []

    for _,row in tqdm(df_fa.iterrows(), desc="Processing dataset", total=len(df_fa)):
        text = row["cleaned_text"]
        meta = {"title": row["title"], "id": row["id"]}
        chunk = paragraph_chunking(text, meta=meta)
        chunks.extend(chunk)


    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") 
        
    output_dir = Path("data") / "debug_chunks" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
        
    output_file = Path(output_dir /"debug_chunks.csv")
    df_chunks = pd.DataFrame([{"id" : f"{c.meta['id']}_{c.meta['chunk_id']}", "doc_id": c.meta["id"], "chunk_id": c.meta["chunk_id"], "text": c.text} for c in chunks])
    df_chunks.to_csv(str(output_file), encoding="utf-8", mode="a", index=False)

    logging.info(f"Dataset processing completed. Total chunks created: {len(chunks)}")
    logging.info(f"Chunks saved to: {output_file}")
