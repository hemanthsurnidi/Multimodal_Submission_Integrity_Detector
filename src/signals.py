import json
import logging
import math
import re
import urllib.parse
import urllib.request
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from src.extractors import clean_text, chunk_words
from src.indexer import _get_embedder

logger = logging.getLogger(__name__)

_roberta_cache = None
_gpt2_cache = None


def _get_roberta_detector():
    global _roberta_cache
    if _roberta_cache is None:
        _roberta_cache = pipeline(
            "text-classification",
            model="Hello-SimpleAI/chatgpt-detector-roberta",
            truncation=True,
            max_length=512,
        )
    return _roberta_cache


def _get_perplexity_model():
    global _gpt2_cache
    if _gpt2_cache is None:
        tok = AutoTokenizer.from_pretrained("distilgpt2")
        mdl = AutoModelForCausalLM.from_pretrained("distilgpt2")
        mdl.eval()
        _gpt2_cache = (tok, mdl)
    return _gpt2_cache


def _stylometry_score(text):
    """Fast offline heuristic using sentence-length burstiness and vocabulary richness."""
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.split()) >= 3]
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.5

    ttr = len(set(words)) / len(words)
    if len(sentences) >= 2:
        lengths = [len(s.split()) for s in sentences]
        mean_len = sum(lengths) / len(lengths)
        std_len = math.sqrt(sum((x - mean_len) ** 2 for x in lengths) / len(lengths))
        burstiness = std_len / max(mean_len, 1.0)
    else:
        burstiness = 0.35

    # Low burstiness (<0.30) and moderate/uniform TTR tend to look more AI-generated.
    burst_ai = max(0.0, min(1.0, 1.0 - (burstiness / 0.60)))
    ttr_ai = max(0.0, min(1.0, 1.0 - (ttr / 0.75)))
    return 0.65 * burst_ai + 0.35 * ttr_ai


def _roberta_score(text):
    clf = _get_roberta_detector()
    out = clf(text[:1500])[0]
    label = out["label"].lower()
    score = float(out["score"])
    if any(tag in label for tag in ("chatgpt", "ai", "fake", "machine")):
        return score
    return 1.0 - score


def _perplexity_score(text):
    tok, mdl = _get_perplexity_model()
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
    if enc["input_ids"].shape[1] < 5:
        return 0.5
    with torch.no_grad():
        loss = mdl(**enc, labels=enc["input_ids"]).loss
    ppl = math.exp(min(float(loss), 20.0))
    # Perplexity <= 20 -> very predictable (AI-like); >= 80 -> human-like.
    return max(0.0, min(1.0, (80.0 - ppl) / 60.0))


def estimate_ai_probability(chunks, use_models=True):
    """Estimate AI-generated probability (0-100) using a weighted 3-signal ensemble."""
    if not chunks:
        return 0.0, {}

    full_text = " ".join(c["text"] for c in chunks[:5])
    signals = {}
    weights = {}

    # Signal 3: Always-available offline stylometric fallback.
    signals["stylometry"] = _stylometry_score(full_text)
    weights["stylometry"] = 0.15

    if use_models:
        try:
            signals["roberta"] = _roberta_score(full_text)
            weights["roberta"] = 0.50
        except Exception as exc:
            logger.warning("RoBERTa AI detector unavailable, using fallback: %s", exc)

        try:
            signals["perplexity"] = _perplexity_score(full_text)
            weights["perplexity"] = 0.35
        except Exception as exc:
            logger.warning("Perplexity model unavailable, using fallback: %s", exc)

    total_w = sum(weights.values())
    combined = sum(signals[k] * (weights[k] / total_w) for k in signals)
    return round(combined * 100.0, 1), {k: round(v * 100.0, 1) for k, v in signals.items()}


def _fetch_wikipedia_snippets(queries, limit_per_query=2):
    """Query Wikipedia's free public search API with a short timeout."""
    results = []
    seen_titles = set()
    for q in queries:
        try:
            params = urllib.parse.urlencode(
                {"action": "query", "list": "search", "srsearch": q, "srlimit": limit_per_query, "format": "json"}
            )
            url = f"https://en.wikipedia.org/w/api.php?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "IntegrityDetector/1.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("query", {}).get("search", []):
                title = item.get("title", "")
                snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
                if title and snippet and title not in seen_titles:
                    seen_titles.add(title)
                    results.append({"source": f"wikipedia:{title}", "text": clean_text(snippet)})
        except Exception:
            # Silently fall back to local reference_corpus if offline or rate-limited.
            continue
    return results


def _load_local_reference(ref_dir):
    ref_chunks = []
    folder = Path(ref_dir)
    if not folder.exists():
        return ref_chunks

    for path in sorted(folder.glob("*.txt")):
        text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        for piece in chunk_words(text, chunk_size=200, overlap=40):
            ref_chunks.append({"source": path.name, "text": piece})
    return ref_chunks


def check_external_similarity(
    chunks_by_doc, ref_dir="reference_corpus", threshold=0.78, use_wikipedia=True
):
    """Compare submissions against local reference texts + optional Wikipedia snippets."""
    ref_chunks = _load_local_reference(ref_dir)

    if use_wikipedia and chunks_by_doc:
        sample_queries = []
        for doc_chunks in chunks_by_doc.values():
            if doc_chunks:
                words = doc_chunks[0]["text"].split()[:10]
                if len(words) >= 4:
                    sample_queries.append(" ".join(words))
        ref_chunks.extend(_fetch_wikipedia_snippets(sample_queries[:5]))

    if not ref_chunks:
        return {
            doc_id: {"external_similarity_percentage": 0.0, "external_matches": []}
            for doc_id in chunks_by_doc
        }

    embedder = _get_embedder()
    ref_vecs = embedder.encode(
        [r["text"] for r in ref_chunks], normalize_embeddings=True, show_progress_bar=False
    )
    ref_vecs = np.asarray(ref_vecs, dtype="float32")
    ref_index = faiss.IndexFlatIP(ref_vecs.shape[1])
    ref_index.add(ref_vecs)

    results = {}
    for doc_id, doc_chunks in chunks_by_doc.items():
        if not doc_chunks:
            results[doc_id] = {"external_similarity_percentage": 0.0, "external_matches": []}
            continue

        q_vecs = embedder.encode(
            [c["text"] for c in doc_chunks], normalize_embeddings=True, show_progress_bar=False
        )
        q_vecs = np.asarray(q_vecs, dtype="float32")
        scores, indices = ref_index.search(q_vecs, 1)

        matched = 0
        ext_matches = []
        for i, (score_row, idx_row) in enumerate(zip(scores, indices)):
            score = float(score_row[0])
            j = int(idx_row[0])
            if j != -1 and score >= threshold:
                matched += 1
                ext_matches.append(
                    {
                        "source": ref_chunks[j]["source"],
                        "similarity_score": round(score, 2),
                        "query_passage": doc_chunks[i]["text"],
                        "matched_passage": ref_chunks[j]["text"],
                        "location": {
                            "query_page": doc_chunks[i]["page"],
                            "query_timestamp": doc_chunks[i]["timestamp"],
                        },
                    }
                )

        pct = round((matched / len(doc_chunks)) * 100.0, 1)
        results[doc_id] = {
            "external_similarity_percentage": pct,
            "external_matches": ext_matches,
        }

    return results


def calculate_integrity_risk(peer_pct, ext_pct, ai_prob):
    """Assign an overall LOW / MEDIUM / HIGH risk label."""
    if peer_pct >= 50.0 or ext_pct >= 50.0 or ai_prob >= 75.0:
        return "HIGH"
    if peer_pct >= 20.0 or ext_pct >= 20.0 or ai_prob >= 45.0:
        return "MEDIUM"
    return "LOW"
