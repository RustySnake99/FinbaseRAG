import hashlib
import json
import re

from sys import argv
from time import sleep

from dotenv import load_dotenv

from pathlib import Path
import numpy as np
from google import genai
from google.genai import errors, types
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "chunks.json"
VECTORS = ROOT / "embeddings.npy"
META = ROOT / "embeddings.meta"
MODEL = "gemini-embedding-2"
BATCH_SIZE = 20

load_dotenv(ROOT / ".env")

def get_client():
    return genai.Client()
def embed(client, texts):
    """Returns 1 normalized vector per text, waits if rate-limited"""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts[i:i + BATCH_SIZE]]
        for attempt in range(6): # Try 6 times
            try:
                result = client.models.embed_content(model=MODEL, contents=contents)
                break
            except errors.APIError as error:
                if error.code not in (429, 500, 503) or attempt == 5:
                    raise
                print(f"[ERROR]: API currently busy or rate limit has been exceeded (Error Code: {error.code}), waiting 60s....")
                sleep(60)
        if len(result.embeddings) != len(contents):
            raise RuntimeError("[ERROR] Expected one embedding per text!")
        vectors.extend(e.values for e in result.embeddings)
        if len(texts) > 1:
            print(f"Embedded {len(vectors)}/{len(texts)}")
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

def doc_input(chunk):
    return f"[TITLE]: {chunk['document']} | [TEXT]: {chunk['text']}"
def fingerprint(chunks):
    joined = MODEL + "".join(doc_input(x) for x in chunks)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
def tokenize(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return re.findall(r"[a-z0-9]+", text)
def top_indices(scores, k):
    return [int(i) for i in np.argsort(scores)[::-1][:k]]

class Retriever:
    def __init__(self):
        self.chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
        if not (VECTORS.exists() and META.exists() and META.read_text() == fingerprint(self.chunks)):
            raise RuntimeError("[ERROR]: Index missing or out of date....")
        self.vectors = np.load(VECTORS)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.client = get_client()
    def search(self, question, k=5, mode="hybrid", pool=20):
        """mode: 'dense', 'bm25' or 'hybrid'"""
        rankings = []
        if mode in ("dense", "hybrid"):
            query = embed(self.client, [f"task: question answering | query: {question}"])[0]
            rankings.append(top_indices(self.vectors @ query, pool))
        if mode in ("bm25", "hybrid"):
            scores = self.bm25.get_scores(tokenize(question))
            rankings.append([i for i in top_indices(scores, pool) if scores[i] > 0])

        fused = {}
        for i in rankings:
            for rank, j in enumerate(i, start=1):
                fused[j] = fused.get(j, 0) + 1 / (60 + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:k]

        return [{**self.chunks[i], "score": fused[i]} for i in best]

def build():
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    mark = fingerprint(chunks)

    if VECTORS.exists() and META.exists() and META.read_text() == mark:
        print("Index already up-to-date!")
        return
    np.save(VECTORS, embed(get_client(), [doc_input(c) for c in chunks]))

    META.write_text(mark)
    print(f"Saved {len(chunks)} embeddings to {VECTORS.name}")

if __name__ == "__main__":
    if len(argv) == 1:
        build()
    else:
        for i in Retriever().search(" ".join(argv[1:])):
            print(f"\n[{i['id']}] {i['document']}\nPage: {i['page']} | {i['section']}")
            print(i['text'].split("\n", 1)[1][:250], "\n")