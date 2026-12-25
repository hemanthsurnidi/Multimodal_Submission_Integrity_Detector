import json
import subprocess
import tempfile
import wave
from pathlib import Path

import av
import numpy as np
from docx import Document
from fpdf import FPDF

OUT_DIR = Path("sample_submissions")

SHARED_PROMPT = (
    "Case Competition Prompt: Evaluate an enterprise operational strategy for scaling regional "
    "operations over a five-year horizon. Address capital allocation, vendor risk, technology "
    "infrastructure, and measurable key performance indicators. All teams must include clear "
    "financial assumptions, implementation milestones, and risk mitigation plans in their executive "
    "summary and supporting technical appendix. Submissions must follow standard academic citation "
    "rules, avoid unsupported market projections, and present unit economics across base, upside, "
    "and downside scenarios. Reviewers will grade clarity of reasoning, operational feasibility, "
    "environmental sustainability metrics, workforce readiness, and customer retention targets. "
    "Please ensure that every quantitative claim references a verifiable operational lever, "
    "benchmark, or sensitivity table. Do not alter the prompt header above when submitting your "
    "final executive report, and restrict your analytical response to the sections below. "
    "All competing teams are subject to automated originality verification across peer submissions "
    "and external reference corpora prior to final judging by the evaluation committee. "
    "Ensure all charts, tables, and appendix notes are clearly labeled with units and timeframes "
    "before uploading your final PDF, DOCX, or video pitch to the competition portal."
)


class _ReportPDF(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()} of {{nb}}", align="C")


def _write_pdf(path, title, sections):
    """Create a realistic formatted PDF report with title, headings, and page footers."""
    pdf = _ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.alias_nb_pages()

    for page_idx, (heading, body) in enumerate(sections, start=1):
        pdf.add_page()
        if page_idx == 1:
            pdf.set_font("Helvetica", "B", 15)
            pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "I", 9)
            pdf.cell(
                0,
                6,
                "Case Competition Submission | Academic Integrity Evaluation",
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(4)

        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body)

    pdf.output(str(path))


def _write_docx(path, paragraphs):
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(path)


def _tts_to_pcm(text, mp3_path):
    """Use gTTS to render clear spoken English MP3, then decode to mono PCM."""
    from gtts import gTTS

    gTTS(text=text, lang="en").save(mp3_path)
    chunks = []
    sr = 24000
    with av.open(mp3_path) as inp:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for frame in inp.decode(audio=0):
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.int16), sr


def _write_mp4(mp4_path, spoken_text=None, duration_sec=4):
    """Create an MP4 file (with spoken audio if provided, or silent video-only)."""
    with tempfile.TemporaryDirectory() as tmp:
        pcm = None
        sr = 24000
        if spoken_text:
            mp3_path = str(Path(tmp) / "speech.mp3")
            pcm, sr = _tts_to_pcm(spoken_text, mp3_path)
            duration_sec = max(2, int(np.ceil(len(pcm) / sr)) + 1)

        with av.open(str(mp4_path), mode="w") as container:
            vstream = container.add_stream("mpeg4", rate=10)
            vstream.width = 320
            vstream.height = 240
            vstream.pix_fmt = "yuv420p"

            astream = None
            if spoken_text:
                astream = container.add_stream("aac", rate=sr)
                astream.layout = "mono"

            frame_img = np.zeros((240, 320, 3), dtype=np.uint8)
            frame_img[:, :] = (30, 60, 110)
            for i in range(duration_sec * 10):
                vf = av.VideoFrame.from_ndarray(frame_img, format="rgb24")
                for pkt in vstream.encode(vf):
                    container.mux(pkt)
            for pkt in vstream.encode():
                container.mux(pkt)

            if astream is not None:
                step = 1024
                for start in range(0, len(pcm), step):
                    chunk = pcm[start : start + step]
                    if len(chunk) < step:
                        chunk = np.pad(chunk, (0, step - len(chunk)))
                    af = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
                    af.sample_rate = sr
                    for pkt in astream.encode(af):
                        container.mux(pkt)
                for pkt in astream.encode():
                    container.mux(pkt)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    source_text = (
        "Our regional logistics expansion replaces legacy manual dispatch with automated route "
        "optimization and cold-chain telemetry. By consolidating three underutilized hubs into "
        "one automated cross-docking facility, fleet idle time drops by twenty-eight percent and "
        "on-time delivery rises above ninety-six percent across rural corridors."
    )
    paraphrased_text = (
        "The proposed regional distribution plan swaps out manual scheduling for automated routing "
        "software and temperature-monitored freight sensors. Merging three low-volume depots into "
        "a single automated transfer hub cuts truck waiting periods by nearly thirty percent while "
        "boosting punctual deliveries past ninety-six percent in countryside routes."
    )
    cross_modal_passage = (
        "Cold-chain battery sensors monitor cargo temperature every thirty seconds and alert "
        "warehouse supervisors before perishable inventory spoils during long-haul highway transit."
    )
    ai_essay = (
        "Furthermore, it is important to note that digital transformation plays a pivotal role in "
        "modern enterprise resilience. Moreover, organizations that systematically leverage "
        "data-driven decision making achieve sustainable competitive advantage across dynamic "
        "market landscapes. Additionally, fostering cross-functional collaboration ensures seamless "
        "operational execution, while continuous innovation mitigates emerging technological risks. "
        "In today's rapidly evolving global economy, businesses must prioritize agility, scalability, "
        "and customer-centricity to remain competitive. By integrating advanced analytics and "
        "automated workflows, leadership teams can streamline complex processes, optimize resource "
        "allocation, and drive measurable performance improvements across all departments. "
        "Consequently, investing in robust cloud infrastructure and comprehensive workforce training "
        "initiatives is essential for unlocking long-term operational efficiency. Ultimately, "
        "organizations that embrace holistic modernization strategies will be better positioned to "
        "navigate uncertainty, capitalize on new market opportunities, and deliver enduring value "
        "to stakeholders over the coming decade. In conclusion, strategic alignment remains essential "
        "for long-term value creation."
    )
    ext_copy = (
        "Vertical integration in supply chain management occurs when a firm owns or controls "
        "multiple stages of its production and distribution process. By acquiring upstream "
        "suppliers or downstream distributors, organizations reduce transaction costs and secure "
        "critical raw materials."
    )

    # 5 PDFs (realistic formatted reports)
    _write_pdf(
        OUT_DIR / "sub_01_original_supply.pdf",
        "Regional Cold-Chain Supply Strategy",
        [
            ("1. Competition Prompt", SHARED_PROMPT),
            (
                "2. Cold-Chain Monitoring Analysis",
                cross_modal_passage
                + " Local farmers gain direct market access and reduce post-harvest spoilage across rural distribution corridors.",
            ),
        ],
    )
    _write_pdf(
        OUT_DIR / "sub_02_exact_copy.pdf",
        "Logistics Hub Consolidation Proposal",
        [("1. Executive Summary", source_text)],
    )
    _write_pdf(
        OUT_DIR / "sub_03_ai_generated.pdf",
        "Enterprise Digital Transformation Brief",
        [("1. Strategic Overview", ai_essay)],
    )
    _write_pdf(
        OUT_DIR / "sub_04_external_wiki.pdf",
        "Vertical Integration in Supply Chains",
        [("1. Literature Summary", ext_copy)],
    )
    (OUT_DIR / "sub_05_corrupted_empty.pdf").write_bytes(b"")

    # 5 DOCX files
    _write_docx(OUT_DIR / "sub_06_source.docx", [source_text])
    _write_docx(OUT_DIR / "sub_07_paraphrased.docx", [paraphrased_text])
    _write_docx(
        OUT_DIR / "sub_08_original_cloud.docx",
        [
            SHARED_PROMPT,
            "Our cloud migration uses Kubernetes autoscaling and multi-region read replicas to "
            "guarantee sub-second checkout latency during seasonal retail traffic spikes. "
            "By separating stateless API pods from managed PostgreSQL clusters and caching "
            "product catalog queries in Redis, we reduce database CPU utilization by half. "
            "Automated canary deployments allow engineering teams to ship weekly updates with "
            "zero downtime and instant rollback triggers whenever error rates exceed one percent. "
            "Quarterly disaster recovery drills validate cross-region failover within five minutes, "
            "ensuring uninterrupted service availability for mobile shoppers and partner merchants "
            "across all three regional territories.",
        ],
    )
    _write_docx(
        OUT_DIR / "sub_09_original_energy.docx",
        [
            SHARED_PROMPT,
            "Deploying rooftop solar panels paired with iron-phosphate battery banks reduces "
            "factory peak-demand utility charges by forty percent within eighteen months. "
            "Smart load controllers shift energy-intensive packaging machinery to midday solar "
            "generation windows while preserving backup capacity for overnight cold storage. "
            "Preventive thermal imaging inspections of inverter cabinets minimize unplanned "
            "electrical downtime across rural manufacturing plants. Excess afternoon generation "
            "is sold back to local municipal feeders under net-metering agreements, creating "
            "a predictable secondary revenue stream that accelerates hardware payback.",
        ],
    )
    _write_docx(
        OUT_DIR / "sub_10_original_fintech.docx",
        [
            SHARED_PROMPT,
            "Instant merchant settlement via unified QR rails lowers working-capital borrowing "
            "needs for neighborhood grocery stores and independent pharmacies. Real-time ledger "
            "reconciliation eliminates manual end-of-day cash counting and cuts payment processing "
            "fees below one-half of one percent per transaction. Small retailers gain automated "
            "daily cash-flow dashboards that qualify them for low-interest inventory credit lines "
            "based on verified digital sales history. Offline-capable SMS payment confirmations "
            "ensure reliable checkout completion even in areas with intermittent cellular coverage.",
        ],
    )

    # 3 MP4 videos (~22s, ~26s, and silent)
    _write_mp4(
        OUT_DIR / "pitch_01_cross_modal.mp4",
        spoken_text=(
            "Hello judges, welcome to our regional agricultural logistics pitch. "
            + cross_modal_passage
            + " By combining real-time cellular alerts with solar-powered refrigeration units, "
            "small cooperatives can cut spoilage by half within one year."
        ),
    )
    _write_mp4(
        OUT_DIR / "pitch_02_original.mp4",
        spoken_text=(
            "Our marine aquaculture cooperative monitors dissolved oxygen levels in coastal shrimp "
            "ponds using low-power floating buoys. Whenever oxygen drops during warm summer nights, "
            "automated paddlewheel aerators turn on within ten seconds to protect stock health. "
            "Field trials across twelve family-owned farms lowered feed waste by eighteen percent "
            "and improved seasonal harvest survival without requiring expensive imported hardware."
        ),
    )
    _write_mp4(OUT_DIR / "pitch_03_silent.mp4", spoken_text=None, duration_sec=3)

    manifest = {
        "description": "Synthetic 13-file multimodal ground-truth dataset",
        "files": [
            {"file": "sub_01_original_supply.pdf", "ground_truth_plagiarized": True, "type": "cross_modal_source", "paired_with": ["pitch_01_cross_modal.mp4"], "notes": "Contains shared prompt on page 1 + spoken passage on page 2"},
            {"file": "sub_02_exact_copy.pdf", "ground_truth_plagiarized": True, "type": "exact_copy", "paired_with": ["sub_06_source.docx"]},
            {"file": "sub_03_ai_generated.pdf", "ground_truth_plagiarized": False, "ground_truth_ai": True, "type": "llm_generated"},
            {"file": "sub_04_external_wiki.pdf", "ground_truth_plagiarized": True, "type": "external_copy", "paired_with": ["reference_corpus/supply_chain_integration.txt"]},
            {"file": "sub_05_corrupted_empty.pdf", "ground_truth_plagiarized": False, "type": "degraded_empty"},
            {"file": "sub_06_source.docx", "ground_truth_plagiarized": True, "type": "peer_source", "paired_with": ["sub_02_exact_copy.pdf", "sub_07_paraphrased.docx"]},
            {"file": "sub_07_paraphrased.docx", "ground_truth_plagiarized": True, "type": "paraphrased", "paired_with": ["sub_06_source.docx"]},
            {"file": "sub_08_original_cloud.docx", "ground_truth_plagiarized": False, "type": "original_with_shared_prompt"},
            {"file": "sub_09_original_energy.docx", "ground_truth_plagiarized": False, "type": "original_with_shared_prompt"},
            {"file": "sub_10_original_fintech.docx", "ground_truth_plagiarized": False, "type": "original_with_shared_prompt"},
            {"file": "pitch_01_cross_modal.mp4", "ground_truth_plagiarized": True, "type": "cross_modal_mp4_pdf", "paired_with": ["sub_01_original_supply.pdf"]},
            {"file": "pitch_02_original.mp4", "ground_truth_plagiarized": False, "type": "original_mp4"},
            {"file": "pitch_03_silent.mp4", "ground_truth_plagiarized": False, "type": "degraded_silent_mp4"},
        ],
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated 13 sample files + dataset_manifest.json in {OUT_DIR}/")


if __name__ == "__main__":
    main()
