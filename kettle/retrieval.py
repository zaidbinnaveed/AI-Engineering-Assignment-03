"""Compare whole-document and section-level cosine search in ChromaDB."""

from functools import cached_property
import os
from pathlib import Path
import re
from uuid import uuid4

import chromadb

DOCUMENTS = Path(__file__).resolve().parents[1] / "data" / "documents"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Corpus:
    def __init__(self, directory=DOCUMENTS):
        self.documents = {
            path.name: path.read_text(encoding="utf-8").strip()
            for path in sorted(directory.glob("*.txt"))
        }
        if not self.documents:
            raise ValueError("No café documents found.")
        self.client = chromadb.EphemeralClient()
        self.namespace = uuid4().hex

    @cached_property
    def encoder(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        return (AutoTokenizer.from_pretrained(EMBEDDING_MODEL),
                AutoModel.from_pretrained(EMBEDDING_MODEL))

    def _embed(self, texts):
        import torch
        from torch.nn.functional import normalize

        tokenizer, model = self.encoder
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=512,
                           return_tensors="pt")
        with torch.inference_mode():
            # BGE small English uses the first token as the sentence representation.
            vectors = model(**tokens).last_hidden_state[:, 0]
            return normalize(vectors, dim=1).numpy()

    @cached_property
    def whole(self):
        return self._index("kettle_whole", False)

    @cached_property
    def sections(self):
        return self._index("kettle_sections", True)

    def _index(self, collection_name, by_section):
        collection = self.client.create_collection(
            f"{collection_name}_{self.namespace}", embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        ids, texts, metadata = [], [], []
        for source, document in self.documents.items():
            sections = re.split(r"\n(?=[A-Z][A-Z0-9 /&'?!(),.-]{2,}\r?$)", document,
                                flags=re.MULTILINE) if by_section else [document]
            for number, section in enumerate(sections):
                section = section.strip()
                ids.append(f"{source}:{number}")
                texts.append(section)
                metadata.append({"source": source, "section": section.splitlines()[0]})
        collection.upsert(ids=ids, documents=texts, metadatas=metadata,
                          embeddings=self._embed(texts))
        return collection

    def search(self, query, top_k=3, *, by_section=True):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("top_k must be an integer from 1 to 10")
        collection = self.sections if by_section else self.whole
        scope = {}
        if by_section and re.search(r"\b(?:street address|address|located)\b", query, re.IGNORECASE):
            location = {"section": "WHERE WE ARE"}
            if collection.get(where=location, include=[])["ids"]:
                scope["where"] = location
        vector = self._embed([QUERY_PREFIX + query])
        result = collection.query(query_embeddings=vector,
                                  n_results=min(top_k, collection.count()), **scope)
        return [
            dict(meta, text=content, distance=round(distance, 4))
            for meta, content, distance in zip(
                result["metadatas"][0], result["documents"][0], result["distances"][0],
                strict=True,
            )
        ]
