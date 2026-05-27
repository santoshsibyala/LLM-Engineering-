"""
IssueWhisperer — ingest closed GitHub issues into a Chroma vector store.

One issue (title + body + top comments) becomes one searchable document.
At query time we'll surface similar past issues so the LLM can suggest a
resolution based on how earlier issues were fixed.
"""

import os
import time
from pathlib import Path
from typing import Iterator

import requests
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from chromadb import PersistentClient
from tqdm import tqdm
from tenacity import (
    retry,
    wait_exponential,
    stop_after_attempt,
    retry_if_exception_type,
)


load_dotenv(override=True)

# --- Config -----------------------------------------------------------------
REPO = "langchain-ai/langchain"
DB_NAME = str(Path(__file__).parent / "issues_db")
COLLECTION = "issues"
EMBEDDING_MODEL = "text-embedding-3-small"
MAX_ISSUES = 2000
MAX_COMMENTS_PER_ISSUE = 10
MIN_WORDS = 30                          # drop tiny issues — no signal
MAX_TOKENS_PER_DOC = 7000               # under the 8192 per-input limit, with headroom
EMBED_BATCH_SIZE = 50                   # smaller batch to stay under cumulative token limits

# text-embedding-3-* uses the cl100k_base tokenizer.
_tokenizer = tiktoken.get_encoding("cl100k_base")


def truncate_to_tokens(text: str, max_tokens: int = MAX_TOKENS_PER_DOC) -> str:
    # disallowed_special=() — treat strings like "<|endoftext|>" as plain text
    # (they appear in LangChain issues where users paste tokenizer debug output).
    tokens = _tokenizer.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    return _tokenizer.decode(tokens[:max_tokens]) + "\n\n[...truncated for embedding...]"

GITHUB_API = "https://api.github.com"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
HEADERS = {
    "Accept": "application/vnd.github+json",
    "Authorization": f"Bearer {GITHUB_TOKEN}" if GITHUB_TOKEN else "",
    "X-GitHub-Api-Version": "2022-11-28",
}

openai_client = OpenAI()


# --- GitHub fetch -----------------------------------------------------------
class RateLimited(Exception):
    """Raised when GitHub returns a rate-limit response; tenacity will retry."""


@retry(
    wait=wait_exponential(min=2, max=60),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((RateLimited, requests.RequestException)),
)
def github_get(url: str, params: dict | None = None):
    r = requests.get(url, headers=HEADERS, params=params, timeout=30)
    if r.status_code == 403 and "rate limit" in r.text.lower():
        reset = int(r.headers.get("x-ratelimit-reset", time.time() + 60))
        sleep_for = max(reset - time.time(), 1)
        print(f"\n[rate-limited] sleeping {sleep_for:.0f}s")
        time.sleep(sleep_for)
        raise RateLimited("retrying after rate-limit window")
    r.raise_for_status()
    return r.json()


def iter_closed_issues(max_count: int) -> Iterator[dict]:
    """Yield closed (non-PR) issues from REPO, newest first."""
    page = 1
    yielded = 0
    while yielded < max_count:
        data = github_get(
            f"{GITHUB_API}/repos/{REPO}/issues",
            params={
                "state": "closed",
                "per_page": 100,
                "page": page,
                "sort": "updated",
                "direction": "desc",
            },
        )
        if not data:
            return
        for issue in data:
            if "pull_request" in issue:
                continue
            yield issue
            yielded += 1
            if yielded >= max_count:
                return
        page += 1


def fetch_comments(issue_number: int) -> list[dict]:
    comments = github_get(
        f"{GITHUB_API}/repos/{REPO}/issues/{issue_number}/comments"
    )
    return comments[:MAX_COMMENTS_PER_ISSUE]


# --- Build the searchable document ------------------------------------------
def issue_to_document(issue: dict) -> dict:
    """Compose one searchable document per issue: title + body + top comments."""
    comments = fetch_comments(issue["number"]) if issue["comments"] else []

    labels = [l["name"] for l in issue["labels"]]
    parts = [
        f"# Issue #{issue['number']}: {issue['title']}",
        f"State: {issue['state']}  |  Labels: {', '.join(labels) or '(none)'}",
        "",
        "## Description",
        (issue.get("body") or "").strip() or "(no body)",
    ]
    if comments:
        parts.append("\n## Discussion")
        for c in comments:
            parts.append(f"--- {c['user']['login']} ---")
            parts.append((c.get("body") or "").strip())

    text = truncate_to_tokens("\n".join(parts))
    metadata = {
        "issue_number": issue["number"],
        "title": issue["title"],
        "url": issue["html_url"],
        "state": issue["state"],
        "labels": ",".join(labels),
        "created_at": issue["created_at"],
        "closed_at": issue.get("closed_at") or "",
        "comments_count": issue["comments"],
    }
    return {"id": str(issue["number"]), "text": text, "metadata": metadata}


# --- Embeddings + Chroma ----------------------------------------------------
@retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(3), reraise=True)
def _embed_one_batch(batch: list[str]) -> list[list[float]]:
    emb = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=batch).data
    return [e.embedding for e in emb]


def embed_batch(texts: list[str], batch_size: int = EMBED_BATCH_SIZE) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in tqdm(range(0, len(texts), batch_size), desc="embedding"):
        batch = texts[i : i + batch_size]
        # guard: empty inputs make the API 400 — substitute a placeholder
        batch = [t if t.strip() else "(empty)" for t in batch]
        vectors.extend(_embed_one_batch(batch))
    return vectors


def write_to_chroma(documents: list[dict], vectors: list[list[float]]) -> None:
    chroma = PersistentClient(path=DB_NAME)
    if COLLECTION in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(COLLECTION)
    collection = chroma.get_or_create_collection(COLLECTION)
    collection.add(
        ids=[d["id"] for d in documents],
        embeddings=vectors,
        documents=[d["text"] for d in documents],
        metadatas=[d["metadata"] for d in documents],
    )
    print(f"\nIndexed {collection.count()} issues in {DB_NAME}")


# --- Main -------------------------------------------------------------------
def main():
    if not GITHUB_TOKEN:
        raise SystemExit(
            "Set GITHUB_TOKEN in your .env "
            "(a personal access token with the 'public_repo' scope is enough)."
        )

    print(f"Fetching up to {MAX_ISSUES} closed issues from {REPO}...")
    issues = list(
        tqdm(iter_closed_issues(MAX_ISSUES), total=MAX_ISSUES, desc="issues")
    )

    print(f"Got {len(issues)} closed issues. Building documents...")
    docs = [issue_to_document(i) for i in tqdm(issues, desc="docs")]
    docs = [d for d in docs if len(d["text"].split()) >= MIN_WORDS]
    print(f"{len(docs)} documents after filtering small issues.")

    vectors = embed_batch([d["text"] for d in docs])
    write_to_chroma(docs, vectors)
    print("Ingestion complete.")


if __name__ == "__main__":
    main()
