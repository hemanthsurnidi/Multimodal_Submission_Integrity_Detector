import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Cache the embedding model so it is only loaded once per run.
_model_cache = {}


def _get_embedder(model_name="all-MiniLM-L6-v2"):
    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def build_index(chunks, model_name="all-MiniLM-L6-v2"):
    """Embed all chunks into normalized vectors and store them in FAISS."""
    if not chunks:
        return None, np.empty((0, 384), dtype="float32")

    model = _get_embedder(model_name)
    texts = [c["text"] for c in chunks]

    # Normalized vectors let us use inner product (IndexFlatIP) as cosine similarity.
    embeddings = model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings


def find_boilerplate_chunks(chunks, index, embeddings, sim_threshold=0.75, min_docs=3):
    """Identify template/prompt chunks repeated across many submissions."""
    total_docs = len({c["doc_id"] for c in chunks})
    if total_docs < 4 or index is None:
        return set()

    required_docs = max(min_docs, int(total_docs * 0.30))
    k = min(len(chunks), 25)
    scores, indices = index.search(embeddings, k)

    boilerplate = set()
    for i in range(len(chunks)):
        matched_docs = set()
        for score, j in zip(scores[i], indices[i]):
            if j == -1:
                continue
            if score >= sim_threshold:
                matched_docs.add(chunks[j]["doc_id"])
        if len(matched_docs) >= required_docs:
            boilerplate.add(i)

    return boilerplate


def _build_location(query_chunk, match_chunk):
    """Format page numbers or video timestamps to match the report schema."""
    loc = {}
    if query_chunk["page"] is not None:
        loc["query_page"] = query_chunk["page"]
    else:
        loc["query_timestamp"] = query_chunk["timestamp"]

    if match_chunk["page"] is not None:
        loc["matched_page"] = match_chunk["page"]
    else:
        loc["matched_timestamp"] = match_chunk["timestamp"]
    return loc


def compute_peer_similarity(chunks, index, embeddings, threshold=0.65):
    """Compare each document against all others (excluding self-matches and boilerplate)."""
    if not chunks or index is None:
        return {}

    boilerplate_idx = find_boilerplate_chunks(chunks, index, embeddings)

    doc_chunk_indices = {}
    for idx, chunk in enumerate(chunks):
        doc_chunk_indices.setdefault(chunk["doc_id"], []).append(idx)

    k = min(len(chunks), 15)
    scores, indices = index.search(embeddings, k)

    results = {}
    for doc_id, idx_list in doc_chunk_indices.items():
        active_indices = [i for i in idx_list if i not in boilerplate_idx]
        if not active_indices:
            results[doc_id] = {
                "peer_similarity_percentage": 0.0,
                "peer_matches": [],
                "multimodal_matches": [],
                "boilerplate_chunks_skipped": len(idx_list),
            }
            continue

        matched_count = 0
        peer_matches = []
        multimodal_matches = []

        for i in active_indices:
            query_chunk = chunks[i]
            best_match = None

            for score, j in zip(scores[i], indices[i]):
                if j == -1 or j in boilerplate_idx:
                    continue
                candidate = chunks[j]
                # Exclude self-matches from the same file.
                if candidate["doc_id"] == doc_id:
                    continue
                if score >= threshold:
                    best_match = (float(score), candidate)
                    break

            if best_match is None:
                continue

            score, match_chunk = best_match
            matched_count += 1
            entry = {
                "matched_file": match_chunk["doc_id"],
                "similarity_score": round(score, 2),
                "query_passage": query_chunk["text"],
                "matched_passage": match_chunk["text"],
                "location": _build_location(query_chunk, match_chunk),
            }

            is_cross_modal = (
                query_chunk["modality"] != match_chunk["modality"]
                and "mp4" in (query_chunk["modality"], match_chunk["modality"])
            )
            if is_cross_modal:
                multimodal_matches.append(entry)
            else:
                peer_matches.append(entry)

        pct = round((matched_count / len(active_indices)) * 100.0, 1)
        results[doc_id] = {
            "peer_similarity_percentage": pct,
            "peer_matches": peer_matches,
            "multimodal_matches": multimodal_matches,
            "boilerplate_chunks_skipped": len(idx_list) - len(active_indices),
        }

    return results
