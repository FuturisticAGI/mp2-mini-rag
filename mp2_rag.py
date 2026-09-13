"""MP2 · Mini-RAG — Ask Your Documents
=====================================

An end-to-end RAG pipeline over a small corpus of Sherlock Holmes story
summaries.

    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence:
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/*.jsonl

Implementation notes
--------------------
1.  Chunking is paragraph- and section-aware rather than fixed-window.
    The corpus has a consistent shape — a title line, then blank-line
    separated blocks, where section headers are short lines with no
    terminal punctuation. Chunks are packed from whole sentences up to
    TARGET_CHUNK_SIZE and never cross a section boundary, so the
    "[Source: <title> — <section>]" citation the brief asks for is always
    accurate rather than approximate.

2.  Each chunk is embedded with its story title and section name
    prepended. The raw text is what gets stored and shown; the augmented
    string is what gets vectorised. Section names repeat across stories
    ("Holmes Investigates" appears in both 01 and 02), so the bare
    paragraph text alone is weaker at telling the stories apart.

3.  Qdrant's Python client changed its API: `search()` was deprecated in
    favour of `query_points()` and has since been removed (gone as of
    1.19). `recreate_collection()` is likewise deprecated. Both call
    sites below try the modern method first and fall back to the legacy
    one, so this runs on old and new clients alike.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters
EMBED_BATCH_SIZE  = 128   # inputs per embedding API call
UPSERT_BATCH_SIZE = 100   # points per Qdrant upsert

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:  # dotenv is optional; `source .env` also works
    pass

for _required in ("OPENAI_API_KEY", "QDRANT_URL"):
    if not os.environ.get(_required):
        sys.exit(
            f"{_required} is not set.\n"
            "  Open the .env file next to this script and paste your credentials in,\n"
            "  then run again. See README.md for where to get them."
        )

openai = OpenAI()

# QDRANT_URL=local selects qdrant-client's embedded mode: the vector store
# runs in-process and persists to ./qdrant_local, with no server, no Docker
# and no network. Behaviour is the same as a real Qdrant at this scale, and
# it keeps the project runnable inside a locked-down lab sandbox.
_qdrant_url = os.environ["QDRANT_URL"].strip()

if _qdrant_url.lower() in ("local", ":memory:"):
    QDRANT_MODE = "embedded"
    qdrant = QdrantClient(path=str(Path(__file__).parent / "qdrant_local"))
else:
    QDRANT_MODE = "server"
    qdrant = QdrantClient(
        url=_qdrant_url,
        api_key=os.environ.get("QDRANT_API_KEY"),
    )


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in the corpus directory.

    Returns a list of dicts, each with: source (filename), title (first line),
    and text (full content).
    """
    docs: list[dict[str, Any]] = []

    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            print(f"  ! skipping empty file: {path.name}")
            continue

        # The title is the first non-empty line of the file.
        title = next(
            (line.strip() for line in text.splitlines() if line.strip()),
            path.stem,
        )

        docs.append({"source": path.name, "title": title, "text": text})

    if not docs:
        raise FileNotFoundError(f"No .txt files found in {corpus_dir}")

    return docs


# ─── Step 2: Chunk each document ────────────────────────────────────────

# A section header is a short standalone line carrying no terminal
# punctuation — "The Vigil", "Escape", "The Carbuncle". Body paragraphs in
# this corpus always end in a full stop or a closing quotation mark.
_MAX_HEADER_CHARS = 80
_MAX_HEADER_WORDS = 10
_TERMINAL_PUNCT   = '.!?,;:"\u201d'


def _is_section_header(block: str) -> bool:
    """Heuristic: does this block look like a section header?"""
    if "\n" in block:
        return False
    if len(block) > _MAX_HEADER_CHARS:
        return False
    if len(block.split()) > _MAX_HEADER_WORDS:
        return False
    return block[-1] not in _TERMINAL_PUNCT


def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences on terminal punctuation."""
    # Two fixed-width alternatives: Python's re rejects variable-width
    # lookbehind, so "ends in .!?" and "ends in .!? plus a closing quote"
    # are expressed separately.
    parts = re.split(r'(?<=[.!?])\s+|(?<=[.!?][\"\u201d])\s+', paragraph.strip())
    return [p.strip() for p in parts if p.strip()]


def _pack_sentences(sentences: list[str]) -> list[str]:
    """Pack sentences into chunks of up to TARGET_CHUNK_SIZE characters.

    When a chunk is closed, its trailing sentences (up to CHUNK_OVERLAP
    characters' worth) are carried forward into the next one, so context
    straddling a chunk boundary is not lost. Boundaries always fall
    between sentences, never mid-word.
    """
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        # Close the current chunk if this sentence would overflow it.
        if current and current_len + len(sentence) + 1 > TARGET_CHUNK_SIZE:
            chunks.append(" ".join(current))

            overlap: list[str] = []
            overlap_len = 0
            for prior in reversed(current):
                if overlap_len + len(prior) > CHUNK_OVERLAP:
                    break
                overlap.insert(0, prior)
                overlap_len += len(prior) + 1

            current = overlap
            current_len = overlap_len

        current.append(sentence)
        current_len += len(sentence) + 1

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into smaller chunks.

    Each chunk is a dict with: source, title, section, text, embed_text.

    Blocks are read in order. A header block updates the running section
    label; body blocks accumulate under it. Each section is packed
    separately, so no chunk ever spans two sections and every chunk can
    be cited precisely.
    """
    blocks = [b.strip() for b in doc["text"].split("\n\n") if b.strip()]

    # Block 0 is the story title, already captured in doc["title"].
    if blocks and blocks[0] == doc["title"]:
        blocks = blocks[1:]

    # Paragraphs before the first header belong to the opening passage.
    sections: list[tuple[str, list[str]]] = [("Opening", [])]

    for block in blocks:
        if _is_section_header(block):
            sections.append((block, []))
        else:
            sections[-1][1].append(block)

    chunks: list[dict[str, Any]] = []

    for section_name, paragraphs in sections:
        if not paragraphs:
            continue

        sentences: list[str] = []
        for paragraph in paragraphs:
            sentences.extend(_split_sentences(paragraph))

        for text in _pack_sentences(sentences):
            chunks.append({
                "source":  doc["source"],
                "title":   doc["title"],
                "section": section_name,
                "text":    text,
                # Title and section are prepended for embedding only, to
                # help retrieval discriminate between stories that share
                # section names.
                "embed_text": f"{doc['title']} — {section_name}\n\n{text}",
            })

    return chunks


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors, in the same order as inputs.
    """
    if not texts:
        return []

    vectors: list[list[float]] = []

    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        response = openai.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        # The API does not guarantee ordering, but each item carries its
        # index — sort on it rather than trusting the response order.
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(item.embedding for item in ordered)

    return vectors


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Create (or recreate) the Qdrant collection."""
    params = VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)

    # Preferred path on modern clients; recreate_collection is deprecated.
    if hasattr(qdrant, "collection_exists"):
        if qdrant.collection_exists(COLLECTION_NAME):
            qdrant.delete_collection(COLLECTION_NAME)
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=params,
        )
    else:
        qdrant.recreate_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=params,
        )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert it into Qdrant."""
    if not chunks:
        raise ValueError("No chunks to ingest — check load_corpus/chunk_document")

    vectors = embed_texts([chunk["embed_text"] for chunk in chunks])

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload=chunk,
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        batch = points[start:start + UPSERT_BATCH_SIZE]
        qdrant.upsert(collection_name=COLLECTION_NAME, points=batch, wait=True)
        print(f"  upserted {start + len(batch)}/{len(points)} points")


# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks for a query, ranked by cosine similarity."""
    query_vector = embed_texts([query])[0]

    # query_points is the current API; search was removed in qdrant-client
    # 1.19 after a long deprecation.
    if hasattr(qdrant, "query_points"):
        response = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=k,
            with_payload=True,
        )
        scored = response.points
    else:
        scored = qdrant.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=k,
            with_payload=True,
        )

    results: list[dict[str, Any]] = []
    for point in scored:
        payload = dict(point.payload or {})
        payload["score"] = point.score
        results.append(payload)

    return results


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


def _format_context(chunks: list[dict[str, Any]]) -> str:
    """Render retrieved chunks into a context block for the LLM."""
    return "\n\n".join(
        f"[Source: {chunk['title']} — {chunk['section']}]\n{chunk['text']}"
        for chunk in chunks
    )


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call the LLM, return the result."""
    started = time.perf_counter()

    chunks = retrieve(question, k=k)

    if not chunks:
        return {
            "question":   question,
            "answer":     "No relevant excerpts were retrieved, so I cannot answer.",
            "citations":  [],
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }

    user_message = (
        f"Question: {question}\n\n"
        f"Excerpts:\n\n{_format_context(chunks)}"
    )

    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
    )

    citations = [
        {
            "source":  chunk["source"],
            "title":   chunk["title"],
            "section": chunk["section"],
            "score":   round(chunk.get("score", 0.0), 4),
        }
        for chunk in chunks
    ]

    return {
        "question":   question,
        "answer":     response.choices[0].message.content.strip(),
        "citations":  citations,
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
