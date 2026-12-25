import argparse
import logging

from src.extractors import ingest_folder
from src.indexer import build_index, compute_peer_similarity
from src.reporter import build_document_report, write_reports
from src.signals import (
    calculate_integrity_risk,
    check_external_similarity,
    estimate_ai_probability,
)


def main():
    parser = argparse.ArgumentParser(
        description="Multimodal Submission Integrity & Plagiarism Detection Engine"
    )
    parser.add_argument("--input_dir", required=True, help="Folder of PDF, DOCX, and MP4 submissions")
    parser.add_argument("--output_dir", required=True, help="Folder to save JSON and Markdown reports")
    parser.add_argument("--ref_dir", default="reference_corpus", help="Local external reference folder")
    parser.add_argument("--whisper_model", default="tiny", help="Whisper model size (tiny, base)")
    parser.add_argument("--threshold", type=float, default=0.65, help="Cosine similarity threshold")
    parser.add_argument("--no_web", action="store_true", help="Disable live Wikipedia lookup")
    parser.add_argument("--no_ai_models", action="store_true", help="Use offline stylometry only for AI check")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print(f"[1/4] Reading submissions from: {args.input_dir}")
    ingested = ingest_folder(args.input_dir, whisper_model=args.whisper_model)
    chunks = ingested["chunks"]
    warnings = ingested["warnings"]

    chunks_by_doc = {}
    for c in chunks:
        chunks_by_doc.setdefault(c["doc_id"], []).append(c)

    print(f"[2/4] Indexing {len(chunks)} chunks across {len(chunks_by_doc)} readable files...")
    index, embeddings = build_index(chunks)
    peer_results = compute_peer_similarity(chunks, index, embeddings, threshold=args.threshold)

    print("[3/4] Running external reference & AI-content checks...")
    ext_results = check_external_similarity(
        chunks_by_doc,
        ref_dir=args.ref_dir,
        threshold=args.threshold,
        use_wikipedia=not args.no_web,
    )

    reports = []
    for doc_id, doc_chunks in chunks_by_doc.items():
        p_res = peer_results.get(
            doc_id, {"peer_similarity_percentage": 0.0, "peer_matches": [], "multimodal_matches": []}
        )
        e_res = ext_results.get(
            doc_id, {"external_similarity_percentage": 0.0, "external_matches": []}
        )
        ai_prob, ai_bd = estimate_ai_probability(doc_chunks, use_models=not args.no_ai_models)
        risk = calculate_integrity_risk(
            p_res["peer_similarity_percentage"],
            e_res["external_similarity_percentage"],
            ai_prob,
        )
        reports.append(build_document_report(doc_id, risk, p_res, e_res, ai_prob, ai_bd))

    print(f"[4/4] Writing reports to: {args.output_dir}")
    write_reports(reports, warnings, args.output_dir)

    print("\n--- Integrity Summary ---")
    for r in reports:
        s = r["scores"]
        print(
            f"  {r['document_id']:<30} | Risk: {r['total_integrity_risk']:<6} | "
            f"Peer: {s['peer_similarity_percentage']:>5.1f}% | "
            f"Ext: {s['external_similarity_percentage']:>5.1f}% | "
            f"AI: {s['ai_generated_probability']:>5.1f}%"
        )
    if warnings:
        print("\nSkipped / Degraded Files:")
        for w in warnings:
            print(f"  - {w['file']}: {w['warning']}")

    print(
        f"\nDone! Evaluated {len(reports)} readable files ({len(warnings)} warnings). "
        f"Full JSON/MD reports saved in: {args.output_dir}/summary_matrix.md"
    )


if __name__ == "__main__":
    main()
