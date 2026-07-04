import os
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ml.embeddings.encoder import Encoder
from backend.core.config import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"

class BatchEncoder:
    def __init__(self, batch_size=256):
        self.batch_size = batch_size
        self.encoder = Encoder()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def process_corpus(self):
        passages_file = PROCESSED_DIR / "passages.jsonl"
        cache_file = CACHE_DIR / "embeddings.npy"
        mapping_file = CACHE_DIR / "doc_mapping.json"

        if cache_file.exists() and mapping_file.exists():
            print("Cache exists. Skipping batch generation.")
            return

        print("Generating embeddings for corpus...")
        doc_mapping = []
        all_embeddings = []
        
        batch_texts = []
        batch_ids = []

        with open(passages_file, 'r') as f:
            for line in tqdm(f):
                record = json.loads(line)
                batch_texts.append(record["title"] + " " + record["text"])
                batch_ids.append(record["doc_id"])

                if len(batch_texts) >= self.batch_size:
                    emb = self.encoder.encode(batch_texts)
                    all_embeddings.append(emb)
                    doc_mapping.extend(batch_ids)
                    batch_texts = []
                    batch_ids = []

        # process remaining
        if batch_texts:
            emb = self.encoder.encode(batch_texts)
            all_embeddings.append(emb)
            doc_mapping.extend(batch_ids)

        if all_embeddings:
            final_embeddings = np.vstack(all_embeddings)
            
            # Save cache
            np.save(cache_file, final_embeddings)
            with open(mapping_file, 'w') as f:
                json.dump(doc_mapping, f)
            print(f"Saved {len(doc_mapping)} embeddings to {cache_file}")

if __name__ == "__main__":
    batch_encoder = BatchEncoder()
    batch_encoder.process_corpus()
