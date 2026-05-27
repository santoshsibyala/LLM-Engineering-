"""
IssueWhisperer — answer questions about LangChain by retrieving similar past issues.

RAG advanced techniques in this pipeline:
  1. QUERY REWRITING        — turn messy user questions into a clean search query.
  2. MULTI-QUERY EXPANSION  — generate several query variants to catch different phrasings.
  3. HYBRID SEARCH          — dense vector search (Chroma) + sparse keyword search (BM25),
                              merged. Critical for issue tracking, where exact error
                              codes / exception names matter and pure semantic search
                              misses them.
  4. LLM RE-RANKING         — a stronger LLM re-orders the merged candidates by
                              relevance (a cheap stand-in for a cross-encoder).
  5. DEDUPLICATION          — drop near-duplicate issues (LangChain has many copies
                              of the same ImportError-style report) before answering.
  6. STRUCTURED ANSWER      — instead of free chat, return a structured response:
                              suggested fix + cited similar issues with links.
"""

import re
from pathlib import Path

import gradio as gr
from chromadb import PersistentClient
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from tenacity import retry, stop_after_attempt, wait_exponential


load_dotenv(override=True)

# --- Config -----------------------------------------------------------------
DB_NAME = str(Path(__file__).parent / "issues_db")
COLLECTION = "issues"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"
RERANK_MODEL = "gpt-4.1-mini"

# Retrieval fan-out
NUM_EXPANDED_QUERIES = 3      # how many query variants to generate
DENSE_K = 12                  # vector hits per query variant
BM25_K = 12                   # keyword hits per query variant
RERANK_POOL = 20              # candidates fed to the re-ranker
FINAL_K = 5                   # final answers shown to the user

# --- Clients ----------------------------------------------------------------
openai_client = OpenAI()
chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_collection(COLLECTION)


# ============================================================================
# CORPUS LOADING + BM25 INDEX (for technique #3: HYBRID SEARCH)
# ============================================================================
# We load every document once and build an in-memory BM25 index. With ~2000
# LangChain issues this is small and fast; for much larger corpora we'd use
# a dedicated keyword index like Tantivy / OpenSearch.

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    """Cheap lowercase tokenizer that keeps identifiers like AgentExecutor intact."""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


print("Loading corpus and building BM25 index...")
_all = collection.get(include=["documents", "metadatas"])
DOCS: list[str] = _all["documents"]
METAS: list[dict] = _all["metadatas"]
IDS: list[str] = _all["ids"]
BM25 = BM25Okapi([_tokenize(d) for d in DOCS])
print(f"Indexed {len(DOCS)} issues.")


# ============================================================================
# DATA MODELS
# ============================================================================
class Hit(BaseModel):
    """One retrieved issue."""

    doc_id: str
    text: str
    metadata: dict
    score: float = 0.0  # raw retriever score; not comparable across retrievers


class QueryVariants(BaseModel):
    queries: list[str] = Field(
        description="Distinct rewordings of the user's question, focused on terms likely to match issue titles and bodies."
    )


class RankedOrder(BaseModel):
    order: list[int] = Field(
        description="Candidate IDs (1-indexed) in descending order of relevance, most relevant first."
    )


# ============================================================================
# TECHNIQUE #1 + #2: QUERY REWRITING + MULTI-QUERY EXPANSION
# ============================================================================
# We ask the LLM to produce N short, search-optimized versions of the user's
# question. Each variant emphasizes a different angle (error message, API
# surface, conceptual phrasing) so we cast a wider semantic net.

@retry(wait=wait_exponential(min=1, max=20), stop=stop_after_attempt(3), reraise=True)
def expand_queries(user_question: str, history: list[dict]) -> list[str]:
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = f"""
You are building search queries for a knowledge base of LangChain GitHub issues.

Conversation so far:
{history_text or "(no prior turns)"}

The user just asked:
{user_question}

Produce exactly {NUM_EXPANDED_QUERIES} short, specific search queries that together
maximize the chance of finding past issues relevant to this question.
- Variant 1: keep the user's exact error / exception names if present.
- Variant 2: rephrase using LangChain API surface terminology.
- Variant 3: a conceptual version (what is the user actually trying to do?).
Each query: under 20 words, no quotes, no numbering.
"""
    response = openai_client.beta.chat.completions.parse(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format=QueryVariants,
    )
    variants = response.choices[0].message.parsed.queries
    # Always include the original question as a fallback variant.
    return [user_question] + variants[:NUM_EXPANDED_QUERIES]


# ============================================================================
# TECHNIQUE #3: HYBRID SEARCH (dense vector + sparse BM25)
# ============================================================================

def dense_search(query: str, k: int = DENSE_K) -> list[Hit]:
    emb = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=[query]).data[0].embedding
    res = collection.query(query_embeddings=[emb], n_results=k)
    return [
        Hit(doc_id=did, text=doc, metadata=meta, score=1.0 - dist)
        for did, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def bm25_search(query: str, k: int = BM25_K) -> list[Hit]:
    scores = BM25.get_scores(_tokenize(query))
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        Hit(doc_id=IDS[i], text=DOCS[i], metadata=METAS[i], score=float(scores[i]))
        for i in top_idx
        if scores[i] > 0
    ]


def hybrid_search(queries: list[str]) -> list[Hit]:
    """Fan out each query through both retrievers; deduplicate by doc id."""
    pool: dict[str, Hit] = {}
    for q in queries:
        for hit in dense_search(q) + bm25_search(q):
            # Keep the first time we saw each issue (preserves earliest-found rank).
            pool.setdefault(hit.doc_id, hit)
    return list(pool.values())


# ============================================================================
# TECHNIQUE #5: DEDUPLICATION (run before re-ranking)
# ============================================================================
# LangChain has many near-identical issues ("cannot import name 'X' from
# 'langchain.Y'"). We collapse hits whose titles are very similar so the
# top-k shows variety instead of the same bug five times.

def _title_signature(meta: dict) -> str:
    title = meta.get("title", "").lower()
    title = re.sub(r"['\"`]", "", title)            # strip quotes that wrap symbol names
    title = re.sub(r"[^a-z0-9 ]+", " ", title)      # normalize punctuation
    title = re.sub(r"\s+", " ", title).strip()
    return title


def dedupe_hits(hits: list[Hit]) -> list[Hit]:
    seen: set[str] = set()
    out: list[Hit] = []
    for h in hits:
        sig = _title_signature(h.metadata)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(h)
    return out


# ============================================================================
# TECHNIQUE #4: LLM RE-RANKING
# ============================================================================
# Cheaper proxy for a real cross-encoder: hand the model the question + each
# candidate snippet and have it return a relevance ordering. We cap the pool
# at RERANK_POOL to keep the prompt cheap.

@retry(wait=wait_exponential(min=1, max=20), stop=stop_after_attempt(3), reraise=True)
def rerank(question: str, hits: list[Hit]) -> list[Hit]:
    hits = hits[:RERANK_POOL]
    snippets = []
    for i, h in enumerate(hits, start=1):
        snippet = h.text[:800]   # keep prompt small; titles + first lines are enough
        snippets.append(f"### Candidate {i} (issue #{h.metadata.get('issue_number')})\n{snippet}")
    user_msg = (
        f"User question:\n{question}\n\n"
        "Re-rank the following candidate issues by relevance to the question. "
        "Return ALL candidate IDs (1-indexed) in descending order of relevance.\n\n"
        + "\n\n".join(snippets)
    )
    response = openai_client.beta.chat.completions.parse(
        model=RERANK_MODEL,
        messages=[
            {"role": "system", "content": "You are a precise document re-ranker."},
            {"role": "user", "content": user_msg},
        ],
        response_format=RankedOrder,
    )
    order = response.choices[0].message.parsed.order
    # Defensive: keep only valid IDs, then append anything the model dropped.
    seen = set()
    ranked: list[Hit] = []
    for i in order:
        if 1 <= i <= len(hits) and i not in seen:
            seen.add(i)
            ranked.append(hits[i - 1])
    for i, h in enumerate(hits, start=1):
        if i not in seen:
            ranked.append(h)
    return ranked


# ============================================================================
# TECHNIQUE #6: STRUCTURED ANSWER
# ============================================================================
# Instead of free-form chat, build a prompt that asks for:
#   - a direct answer / suggested fix
#   - explicit citations to the issue numbers used
# Then we render the cited issues as a clickable list at the bottom.

ANSWER_SYSTEM = """\
You are IssueWhisperer, an assistant that helps users with the LangChain library.
You have been given a small set of CLOSED past GitHub issues that look similar
to the user's question. Use them as primary evidence.

Rules:
- If the past issues clearly resolve the user's question, explain the fix.
- Cite issue numbers inline like (#12345) when you reference an issue.
- If the past issues don't address the question, say so honestly and answer
  from general LangChain knowledge — but mark that part as "general knowledge".
- Keep the answer concise, technical, code-snippet-first when relevant.
- Never invent issue numbers.
"""


def build_messages(question: str, history: list[dict], hits: list[Hit]) -> list[dict]:
    context_blocks = []
    for h in hits:
        m = h.metadata
        context_blocks.append(
            f"Issue #{m.get('issue_number')} — {m.get('title')}\n"
            f"URL: {m.get('url')}\n"
            f"Labels: {m.get('labels') or '(none)'}\n\n"
            f"{h.text[:2500]}"
        )
    context = "\n\n---\n\n".join(context_blocks)
    return (
        [{"role": "system", "content": ANSWER_SYSTEM}]
        + history
        + [
            {
                "role": "user",
                "content": (
                    f"# Question\n{question}\n\n"
                    f"# Similar past issues (use as evidence)\n{context}"
                ),
            }
        ]
    )


@retry(wait=wait_exponential(min=1, max=20), stop=stop_after_attempt(3), reraise=True)
def synthesize_answer(question: str, history: list[dict], hits: list[Hit]) -> str:
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=build_messages(question, history, hits),
    )
    return response.choices[0].message.content


# ============================================================================
# ORCHESTRATION — the full RAG pipeline
# ============================================================================

def answer_question(question: str, history: list[dict]) -> str:
    if not question or not question.strip():
        return "Ask me about a LangChain error, API, or behavior."

    # 1+2. Query rewriting + multi-query expansion
    queries = expand_queries(question, history)

    # 3. Hybrid search across all variants
    candidates = hybrid_search(queries)

    # 5. Deduplicate near-identical issues
    candidates = dedupe_hits(candidates)

    if not candidates:
        return "I couldn't find any similar past issues in the index. Try rephrasing?"

    # 4. LLM re-rank, take top-k
    ranked = rerank(question, candidates)[:FINAL_K]

    # 6. Structured answer with citations
    answer = synthesize_answer(question, history, ranked)

    sources = "\n".join(
        f"- [#{h.metadata.get('issue_number')} — {h.metadata.get('title')}]({h.metadata.get('url')})"
        for h in ranked
    )
    return f"{answer}\n\n---\n\n**Similar past issues**\n{sources}"


# ============================================================================
# GRADIO CHAT UI
# ============================================================================

if __name__ == "__main__":
    demo = gr.ChatInterface(
        fn=answer_question,
        type="messages",
        title="IssueWhisperer — LangChain",
        description=(
            "Ask about errors, APIs, or behavior in LangChain. "
            "I'll retrieve similar past issues and suggest a fix."
        ),
        examples=[
            "Why am I getting 'ImportError: cannot import name AgentExecutor from langchain.agents'?",
            "How do I stream tokens from a ChatOpenAI model?",
            "Chroma persist_directory not saving — what's wrong?",
            "How do I add memory to an agent in LangChain 0.2?",
        ],
        cache_examples=False,
    )
    demo.launch(inbrowser=True)
