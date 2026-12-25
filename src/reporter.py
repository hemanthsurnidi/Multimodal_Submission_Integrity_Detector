import json
from pathlib import Path


def _format_location_text(loc):
    """Turn a location dict into a short human-readable string."""
    parts = []
    if loc.get("query_page") is not None:
        parts.append(f"Query Page {loc['query_page']}")
    elif loc.get("query_timestamp"):
        parts.append(f"Query Video {loc['query_timestamp']}")

    if loc.get("matched_page") is not None:
        parts.append(f"Matched Page {loc['matched_page']}")
    elif loc.get("matched_timestamp"):
        parts.append(f"Matched Video {loc['matched_timestamp']}")
    return " | ".join(parts)


def build_explanation(peer_res, ext_res, ai_prob):
    """Create a short, plain-English summary for reviewers."""
    notes = []
    peer_pct = peer_res["peer_similarity_percentage"]
    ext_pct = ext_res["external_similarity_percentage"]

    if peer_res["peer_matches"]:
        files = sorted({m["matched_file"] for m in peer_res["peer_matches"]})
        notes.append(f"Internal peer similarity of {peer_pct}% matched with {', '.join(files)}.")
    if peer_res["multimodal_matches"]:
        files = sorted({m["matched_file"] for m in peer_res["multimodal_matches"]})
        notes.append(f"Cross-modal overlap detected with {', '.join(files)}.")
    if ext_res["external_matches"]:
        sources = sorted({m["source"] for m in ext_res["external_matches"]})
        notes.append(f"External similarity of {ext_pct}% matched against {', '.join(sources)}.")
    if ai_prob >= 60.0:
        notes.append(f"Elevated AI-generation likelihood ({ai_prob}%).")
    if peer_res.get("boilerplate_chunks_skipped", 0) > 0:
        notes.append(
            f"Discounted {peer_res['boilerplate_chunks_skipped']} shared template/prompt chunk(s)."
        )

    if not notes:
        return "No significant peer, external, or AI-generation overlap detected."
    return " ".join(notes)


def build_document_report(doc_id, risk, peer_res, ext_res, ai_prob, ai_breakdown):
    """Assemble the structured JSON report matching the assessment schema."""
    return {
        "document_id": doc_id,
        "total_integrity_risk": risk,
        "scores": {
            "peer_similarity_percentage": peer_res["peer_similarity_percentage"],
            "external_similarity_percentage": ext_res["external_similarity_percentage"],
            "ai_generated_probability": ai_prob,
        },
        "peer_matches": peer_res["peer_matches"],
        "multimodal_matches": peer_res["multimodal_matches"],
        "external_matches": ext_res["external_matches"],
        "ai_signal_breakdown": ai_breakdown,
        "explanations": build_explanation(peer_res, ext_res, ai_prob),
    }


def _render_match_section(title, matches, source_key="matched_file"):
    if not matches:
        return f"## {title}\nNo matches above threshold.\n\n"

    lines = [f"## {title}\n"]
    for idx, m in enumerate(matches, start=1):
        loc_str = _format_location_text(m.get("location", {}))
        lines.append(
            f"### {idx}. Source: `{m[source_key]}` (Similarity: **{m['similarity_score']}** | {loc_str})\n"
        )
        lines.append(f"- **Query Passage:** \"{m['query_passage']}\"\n")
        lines.append(f"- **Matched Passage:** \"{m['matched_passage']}\"\n\n")
    return "".join(lines)


def write_reports(reports, warnings, output_dir):
    """Write individual .json/.md reports and a batch summary matrix."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for rep in reports:
        stem = Path(rep["document_id"]).stem
        json_path = out / f"{stem}_report.json"
        md_path = out / f"{stem}_report.md"

        json_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

        s = rep["scores"]
        md_lines = [
            f"# Integrity Audit Report: `{rep['document_id']}`\n\n",
            f"**Overall Integrity Risk:** **{rep['total_integrity_risk']}**\n\n",
            "| Signal | Score |\n",
            "| :--- | :--- |\n",
            f"| Internal Peer Similarity | {s['peer_similarity_percentage']}% |\n",
            f"| External / Web Similarity | {s['external_similarity_percentage']}% |\n",
            f"| AI-Generated Probability | {s['ai_generated_probability']}% |\n\n",
            f"**Summary:** {rep['explanations']}\n\n",
            _render_match_section("Peer-to-Peer Matches", rep["peer_matches"]),
            _render_match_section("Cross-Modal Matches (Video/Text)", rep["multimodal_matches"]),
            _render_match_section("External Reference Matches", rep["external_matches"], source_key="source"),
        ]
        md_path.write_text("".join(md_lines), encoding="utf-8")

    summary_data = {
        "total_documents_evaluated": len(reports),
        "skipped_or_warned_files": warnings,
        "results": [
            {
                "document_id": r["document_id"],
                "risk": r["total_integrity_risk"],
                **r["scores"],
                "peer_match_count": len(r["peer_matches"]),
                "multimodal_match_count": len(r["multimodal_matches"]),
            }
            for r in reports
        ],
    }
    (out / "summary_matrix.json").write_text(
        json.dumps(summary_data, indent=2), encoding="utf-8"
    )

    matrix_lines = [
        "# Batch Submission Integrity Summary\n\n",
        "| Document | Risk | Peer % | External % | AI Prob % | Peer Matches | Cross-Modal |\n",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n",
    ]
    for row in summary_data["results"]:
        matrix_lines.append(
            f"| `{row['document_id']}` | **{row['risk']}** | "
            f"{row['peer_similarity_percentage']}% | {row['external_similarity_percentage']}% | "
            f"{row['ai_generated_probability']}% | {row['peer_match_count']} | "
            f"{row['multimodal_match_count']} |\n"
        )

    if warnings:
        matrix_lines.append("\n## Skipped / Degraded File Warnings\n")
        for w in warnings:
            matrix_lines.append(f"- `{w['file']}`: {w['warning']}\n")

    (out / "summary_matrix.md").write_text("".join(matrix_lines), encoding="utf-8")
