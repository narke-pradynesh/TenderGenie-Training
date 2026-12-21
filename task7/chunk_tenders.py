from pathlib import Path
import json
import pymupdf

CHUNK_SIZE = 300
OVERLAP = 50

def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50):
    words = text.split()

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append({
                "text": chunk,
                "start_word": start,
                "end_word" : end
            })

        if end == len(words):
            break

        start = end - overlap
    return chunks