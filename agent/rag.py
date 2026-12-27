"""Retrieval over the site specification (the "R" in RAG).

The spec is split into its numbered sections; a question is matched to the most relevant sections
with TF-IDF and cosine similarity, in plain NumPy.

Why not embeddings and a vector database? The spec has 8 short sections, and its questions share
its words ("tolerance", "slab", "crack"), so keyword matching is exact, free and testable offline.
With hundreds of documents, or questions worded differently from the text, the next step is an
embedding model plus pgvector in the same PostgreSQL; search() would keep the same signature.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

# --- Settings -------------------------------------------------------------------
SPEC = Path("docs/spec.md")
# Filler words that say nothing about the topic
STOP = set("a an and are as at be by can for from has how if in is it its may must no not of on or "
           "the to was what when which with this that there their be do does any all".split())


# --- Prepare the text -----------------------------------------------------------

def words(text: str) -> list[str]:
    """Lower-case words without common filler words; a trailing plural 's' is dropped."""
    return [w.rstrip("s") if len(w) > 3 else w
            for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def split_sections(markdown: str) -> list[dict]:
    """One chunk per '#### ' section: its heading and its text."""
    chunks = []
    for part in re.split(r"^#### ", markdown, flags=re.M)[1:]:     # [0] is the title and intro
        heading, _, body = part.partition("\n")
        chunks.append({"section": heading.strip(), "text": " ".join(body.split())})
    return chunks


# --- Search it with TF-IDF ------------------------------------------------------

class SpecIndex:
    """TF-IDF vectors for every section, built once."""

    def __init__(self, markdown: str):
        """Count each section's words, then weight them so rare words matter more."""
        self.chunks = split_sections(markdown)
        docs = [words(c["section"] + " " + c["text"]) for c in self.chunks]
        self.vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
        counts = np.zeros((len(docs), len(self.vocab)))
        for row, d in enumerate(docs):
            for w in d:
                counts[row, self.vocab[w]] += 1
        df = (counts > 0).sum(axis=0)                               # How many sections use each word
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1           # Rare words count for more
        self.matrix = self.normalise(counts * self.idf)

    @staticmethod
    def normalise(m):
        """Scale each vector to length 1, so long sections don't win just by being long."""
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def search(self, query: str, k: int = 2) -> list[dict]:
        """The k sections most similar to the query, best first, with their score (0 to 1)."""
        q = np.zeros(len(self.vocab))
        for w in words(query):
            if w in self.vocab:
                q[self.vocab[w]] += 1
        scores = self.matrix @ self.normalise(q * self.idf)          # Cosine similarity per section
        best = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 3)} for i in best if scores[i] > 0]


@lru_cache(maxsize=1)
def spec_index() -> SpecIndex:
    """The index for docs/spec.md: built on first use, then reused."""
    return SpecIndex(SPEC.read_text(encoding="utf-8"))
