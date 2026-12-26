"""File ingestion (TXT/PDF), multi-document merging, sample loading, and report exports."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def extract_text_from_upload(uploaded_file: Any) -> Tuple[str, Optional[str]]:
    """Extract UTF-8 text from an uploaded .txt/.md or .pdf file-like object."""
    filename = getattr(uploaded_file, "name", "document")
    suffix = Path(filename).suffix.lower()
    raw_bytes = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if suffix in {".txt", ".md", ".csv"}:
        for encoding in ("utf-8", "latin-1", "cp1252"):
            try:
                return raw_bytes.decode(encoding).strip(), None
            except UnicodeDecodeError:
                continue
        return "", f"Impossible de décoder le fichier texte {filename}."

    if suffix == ".pdf":
        # Try pypdf first, then pdfplumber fallback
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(p.strip() for p in pages if p.strip())
            if text:
                return text, None
        except Exception:
            pass

        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
            text = "\n\n".join(p.strip() for p in pages if p.strip())
            if text:
                return text, None
        except Exception as exc:
            return "", f"Erreur lors de la lecture PDF ({filename}) : {type(exc).__name__}: {exc}"

        return "", f"Aucun texte extractible trouvé dans {filename} (PDF scanné ?)."

    return "", f"Format non supporté pour {filename}. Formats acceptés : .txt, .pdf"


def merge_documents(documents: List[Tuple[str, str]]) -> str:
    """Merge multiple (filename, text) pairs into a single structured corpus."""
    if not documents:
        return ""
    if len(documents) == 1:
        return documents[0][1].strip()
    parts = [f"### Document : {name}\n{content.strip()}" for name, content in documents if content.strip()]
    return "\n\n".join(parts)


def load_sample_texts(path: str | Path = "data/sample_texts.json") -> List[Dict[str, Any]]:
    """Load curated FR/EN test texts for demo & benchmarking."""
    sample_path = Path(path)
    if not sample_path.exists():
        return []
    with sample_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_json_report(
    source_text: str,
    reference_text: str,
    records: List[Dict[str, Any]],
) -> str:
    """Serialize comparison, metrics, and faithfulness audit to formatted JSON."""
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_words": len(source_text.split()),
        "has_reference": bool(reference_text.strip()),
        "results": records,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_markdown_report(
    source_text: str,
    reference_text: str,
    records: List[Dict[str, Any]],
) -> str:
    """Generate a clean Markdown evaluation report ready for download."""
    lines = [
        "# Rapport d'Évaluation — Automated Text Summarization",
        f"- **Date (UTC)** : {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- **Mots source** : {len(source_text.split())}",
        f"- **Référence fournie** : {'Oui' if reference_text.strip() else 'Non'}",
        "",
        "## Tableau comparatif",
        "| Stratégie | Latence (s) | Mots | Compression (%) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | Fidélité (%) | Alerte Hallucination |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def _fmt(val: Any) -> str:
        return "-" if val is None else str(val)

    for r in records:
        alert = "Oui" if r.get("hallucination_alert") else "Non"
        lines.append(
            f"| {r.get('strategy_name', '')} | {_fmt(r.get('latency_s'))} | {_fmt(r.get('summary_words'))} | "
            f"{_fmt(r.get('compression_rate_pct'))} | {_fmt(r.get('rouge1'))} | {_fmt(r.get('rouge2'))} | "
            f"{_fmt(r.get('rougeL'))} | {_fmt(r.get('bleu'))} | {_fmt(r.get('faithfulness_score'))} | {alert} |"
        )

    lines.append("")
    lines.append("## Résumés générés")
    for r in records:
        lines.append(f"### {r.get('strategy_name', '')}")
        lines.append(r.get("summary", ""))
        lines.append("")

    return "\n".join(lines)


def _pdf_safe_text(text: str) -> str:
    """Normalize typographic characters so built-in PDF fonts render cleanly without encoding errors."""
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "«": '"',
        "»": '"',
        "€": "EUR",
        "œ": "oe",
        "Œ": "OE",
        "…": "...",
        "•": "-",
        "→": "->",
        "⚠️": "[!]",
        "⚠": "[!]",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def build_pdf_report(
    source_text: str,
    reference_text: str,
    records: List[Dict[str, Any]],
    ui_lang: str = "fr",
) -> bytes:
    """Generate an organized, easy-to-read PDF report containing summaries and key metrics."""
    is_en = ui_lang == "en"
    title = "Automated Text Summarization - Report" if is_en else "Rapport de Resume Automatique"
    meta_date = f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}"
    meta_words = (
        f"Source length: {len(source_text.split())} words | Reference: {'Yes' if reference_text.strip() else 'No'}"
        if is_en
        else f"Longueur source : {len(source_text.split())} mots | Reference : {'Oui' if reference_text.strip() else 'Non'}"
    )

    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Header banner
        pdf.set_fill_color(37, 99, 235)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 12, _pdf_safe_text(title), ln=True, fill=True, align="C")
        pdf.ln(3)

        # Metadata
        pdf.set_text_color(71, 85, 105)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 6, _pdf_safe_text(meta_date), ln=True)
        pdf.cell(0, 6, _pdf_safe_text(meta_words), ln=True)
        pdf.ln(4)

        # Each strategy section
        for idx, r in enumerate(records, start=1):
            if r.get("error"):
                continue

            name = _pdf_safe_text(f"{idx}. {r.get('strategy_name', 'Strategy')}")
            pdf.set_fill_color(241, 245, 249)
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 8, name, ln=True, fill=True)

            # Metrics line
            comp = r.get("compression_rate_pct")
            faith = r.get("faithfulness_score")
            lat = r.get("latency_s")
            words = r.get("summary_words", 0)
            alert_lbl = (
                ("Alert: Yes" if r.get("hallucination_alert") else "Alert: No")
                if is_en
                else ("Alerte : Oui" if r.get("hallucination_alert") else "Alerte : Non")
            )
            stats_line = (
                f"Words: {words} | Compression: {comp}% | Faithfulness: {faith}/100 | Latency: {lat}s | {alert_lbl}"
                if is_en
                else f"Mots : {words} | Compression : {comp}% | Fidelite : {faith}/100 | Latence : {lat}s | {alert_lbl}"
            )
            if r.get("rouge1") is not None:
                stats_line += f" | ROUGE-1: {r.get('rouge1')} | ROUGE-L: {r.get('rougeL')}"

            pdf.set_text_color(71, 85, 105)
            pdf.set_font("Helvetica", "I", 8.5)
            pdf.multi_cell(0, 5, _pdf_safe_text(stats_line))
            pdf.ln(1)

            # Summary body
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "", 10.5)
            pdf.multi_cell(0, 6, _pdf_safe_text(r.get("summary", "")))
            pdf.ln(5)

        output = pdf.output(dest="S")
        return bytes(output) if isinstance(output, (bytes, bytearray)) else output.encode("latin-1")

    except ImportError:
        # Minimal pure-Python PDF fallback if fpdf2 is not installed
        lines = [title, meta_date, meta_words, ""]
        for r in records:
            if not r.get("error"):
                lines.append(f"=== {r.get('strategy_name', '')} ===")
                lines.append(r.get("summary", ""))
                lines.append("")
        body_text = _pdf_safe_text("\n".join(lines))
        escaped = body_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_lines = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
        for line in escaped.splitlines()[:48]:
            stream_lines.append(f"({line[:95]}) Tj T*")
        stream_lines.append("ET")
        stream_bytes = "\n".join(stream_lines).encode("latin-1", "replace")
        pdf_bytes = (
            b"%PDF-1.4\n1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
            b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
            b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n"
            + f"4 0 obj<< /Length {len(stream_bytes)} >>stream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
            + b"5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n"
            + b"xref\n0 6\n0000000000 65535 f \ntrailer<< /Size 6 /Root 1 0 R >>\nstartxref\n0\n%%EOF"
        )
        return pdf_bytes
