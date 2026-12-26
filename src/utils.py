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
