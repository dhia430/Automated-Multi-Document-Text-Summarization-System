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
    ui_lang: str = "fr",
) -> str:
    """Serialize comparison, metrics, and faithfulness audit to formatted UTF-8 JSON."""
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ui_language": ui_lang,
        "source_words": len(source_text.split()),
        "has_reference": bool(reference_text.strip()),
        "results": records,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_markdown_report(
    source_text: str,
    reference_text: str,
    records: List[Dict[str, Any]],
    ui_lang: str = "fr",
) -> str:
    """Generate a clean Markdown evaluation report localized in FR, EN, or AR."""
    headers = {
        "fr": {
            "title": "# Rapport d'Évaluation — Automated Text Summarization",
            "date": "Date (UTC)",
            "words": "Mots source",
            "ref": "Référence fournie",
            "yes": "Oui",
            "no": "Non",
            "table": "## Tableau comparatif",
            "cols": "| Stratégie | Latence (s) | Mots | Compression (%) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | Fidélité (%) | Alerte |",
            "summaries": "## Résumés générés",
        },
        "en": {
            "title": "# Evaluation Report — Automated Text Summarization",
            "date": "Date (UTC)",
            "words": "Source words",
            "ref": "Reference provided",
            "yes": "Yes",
            "no": "No",
            "table": "## Comparison Table",
            "cols": "| Strategy | Latency (s) | Words | Compression (%) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | Faithfulness (%) | Alert |",
            "summaries": "## Generated Summaries",
        },
        "ar": {
            "title": "# تقرير التقييم — نظام التلخيص التلقائي للنصوص",
            "date": "التاريخ (UTC)",
            "words": "عدد كلمات المصدر",
            "ref": "ملخص مرجعي متوفر",
            "yes": "نعم",
            "no": "لا",
            "table": "## جدول المقارنة",
            "cols": "| الاستراتيجية | الزمن (ث) | الكلمات | نسبة الإيجاز (%) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | الموثوقية (%) | تنبيه |",
            "summaries": "## الملخصات المُنشأة",
        },
    }
    h = headers.get(ui_lang, headers["fr"])

    lines = [
        h["title"],
        f"- **{h['date']}** : {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- **{h['words']}** : {len(source_text.split())}",
        f"- **{h['ref']}** : {h['yes'] if reference_text.strip() else h['no']}",
        "",
        h["table"],
        h["cols"],
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def _fmt(val: Any) -> str:
        return "-" if val is None else str(val)

    for r in records:
        alert = h["yes"] if r.get("hallucination_alert") else h["no"]
        lines.append(
            f"| {r.get('strategy_name', '')} | {_fmt(r.get('latency_s'))} | {_fmt(r.get('summary_words'))} | "
            f"{_fmt(r.get('compression_rate_pct'))} | {_fmt(r.get('rouge1'))} | {_fmt(r.get('rouge2'))} | "
            f"{_fmt(r.get('rougeL'))} | {_fmt(r.get('bleu'))} | {_fmt(r.get('faithfulness_score'))} | {alert} |"
        )

    lines.append("")
    lines.append(h["summaries"])
    for r in records:
        lines.append(f"### {r.get('strategy_name', '')}")
        lines.append(r.get("summary", ""))
        lines.append("")

    return "\n".join(lines)


def _pdf_safe_text(text: str) -> str:
    """Normalize typographic characters & ligatures for fallback Latin-1 PDF fonts."""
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
        "ﬂ": "fl",
        "ﬁ": "fi",
        "…": "...",
        "•": "-",
        "→": "->",
        "⚠️": "[!]",
        "⚠": "[!]",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def _find_unicode_fonts() -> Tuple[Optional[str], Optional[str]]:
    """Locate bundled or system Unicode TTF fonts (regular, bold) supporting Latin + Arabic."""
    root = Path(__file__).resolve().parent.parent / "assets" / "fonts"
    reg_candidates = [
        str(root / "DejaVuSans.ttf"),
        "assets/fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    bold_candidates = [
        str(root / "DejaVuSans-Bold.ttf"),
        "assets/fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    reg = next((p for p in reg_candidates if Path(p).exists()), None)
    bold = next((p for p in bold_candidates if Path(p).exists()), None)
    return reg, bold


def _shape_pdf_text(text: str) -> str:
    """Reshape and apply BiDi ordering when Arabic script is present."""
    clean = text.replace("ﬂ", "fl").replace("ﬁ", "fi")
    if not any("\u0600" <= ch <= "\u06FF" for ch in clean):
        return clean
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        reshaped_lines = []
        for line in clean.splitlines():
            if any("\u0600" <= ch <= "\u06FF" for ch in line):
                reshaped = arabic_reshaper.reshape(line)
                reshaped_lines.append(get_display(reshaped))
            else:
                reshaped_lines.append(line)
        return "\n".join(reshaped_lines)
    except Exception:
        return clean


def build_pdf_report(
    source_text: str,
    reference_text: str,
    records: List[Dict[str, Any]],
    ui_lang: str = "fr",
) -> bytes:
    """Generate a Gemini-style executive synthesis PDF (FR/EN/AR) with accent bars, callouts, and bullets."""
    labels = {
        "fr": {
            "kicker": "AUTOMATED TEXT SUMMARIZATION · SYNTHÈSE NLP/LLMOPS",
            "title": "Fiche de Synthèse Automatique",
            "subtitle": "Résumé structuré, métriques de concision & audit de fidélité",
            "meta": f"Généré (UTC) : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}  |  Source : {len(source_text.split())} mots  |  Référence : {'Oui' if reference_text.strip() else 'Non'}",
            "footer": "Synthèse Automatique — NLP/LLMOps",
            "overview": "Synthèse générale",
            "keypoints": "Points clés",
        },
        "en": {
            "kicker": "AUTOMATED TEXT SUMMARIZATION · NLP/LLMOPS REPORT",
            "title": "Executive Summary Sheet",
            "subtitle": "Structured synthesis, concision metrics & faithfulness audit",
            "meta": f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}  |  Source: {len(source_text.split())} words  |  Reference: {'Yes' if reference_text.strip() else 'No'}",
            "footer": "Automated Summarization — NLP/LLMOps",
            "overview": "Overview",
            "keypoints": "Key Points",
        },
        "ar": {
            "kicker": "AUTOMATED TEXT SUMMARIZATION · NLP/LLMOPS",
            "title": "بطاقة الملخص التنفيذي",
            "subtitle": "ملخص منظم مع مؤشرات الإيجاز وتدقيق الموثوقية",
            "meta": f"التاريخ (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}  |  المصدر: {len(source_text.split())} كلمة  |  مرجع: {'نعم' if reference_text.strip() else 'لا'}",
            "footer": "التلخيص التلقائي للنصوص — NLP/LLMOps",
            "overview": "نظرة عامة",
            "keypoints": "النقاط الرئيسية",
        },
    }
    lbl = labels.get(ui_lang, labels["fr"])

    try:
        from fpdf import FPDF

        reg_font, bold_font = _find_unicode_fonts()
        use_unicode = reg_font is not None

        def _prep(txt: str) -> str:
            cleaned = txt.replace("**", "")
            return _shape_pdf_text(cleaned) if use_unicode else _pdf_safe_text(cleaned)

        class _GeminiPDF(FPDF):
            def footer(self) -> None:
                self.set_y(-13)
                self.set_draw_color(203, 213, 225)
                self.line(15, self.get_y(), 195, self.get_y())
                self.ln(2)
                self.set_font(font_family, "", 8)
                self.set_text_color(100, 116, 139)
                self.cell(120, 5, _prep(lbl["footer"]), align="L")
                self.cell(0, 5, f"Page {self.page_no()} / {{nb}}", align="R")

        pdf = _GeminiPDF()
        pdf.alias_nb_pages()
        pdf.set_margins(15, 15, 15)
        pdf.set_auto_page_break(auto=True, margin=18)
        pdf.add_page()

        if use_unicode:
            pdf.add_font("UniFont", "", reg_font)
            pdf.add_font("UniFont", "B", bold_font or reg_font)
            font_family = "UniFont"
        else:
            font_family = "Helvetica"

        # Top Gemini-style header with left navy vertical bar + teal divider
        top_y = pdf.get_y()
        pdf.set_fill_color(30, 41, 59)  # Navy #1E293B
        pdf.rect(15, top_y, 2.5, 22, style="F")

        pdf.set_x(21)
        pdf.set_font(font_family, "B", 8.5)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(0, 5, _prep(lbl["kicker"]), ln=True)

        pdf.set_x(21)
        pdf.set_font(font_family, "B", 18)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 9, _prep(lbl["title"]), ln=True)

        pdf.set_x(21)
        pdf.set_font(font_family, "B", 10)
        pdf.set_text_color(15, 118, 110)  # Teal #0F766E
        pdf.cell(0, 6, _prep(lbl["subtitle"]), ln=True)

        pdf.ln(2)
        pdf.set_draw_color(15, 118, 110)
        pdf.set_line_width(0.8)
        pdf.line(15, pdf.get_y(), 195, pdf.get_y())
        pdf.set_line_width(0.2)
        pdf.ln(4)

        # Metadata bar
        pdf.set_fill_color(248, 250, 252)
        pdf.set_text_color(71, 85, 105)
        pdf.set_font(font_family, "", 8.5)
        pdf.cell(0, 7, _prep(lbl["meta"]), ln=True, fill=True, align="R" if (ui_lang == "ar" and use_unicode) else "L")
        pdf.ln(5)

        valid_records = [r for r in records if not r.get("error")]
        for idx, r in enumerate(valid_records, start=1):
            if pdf.get_y() > 245:
                pdf.add_page()

            # Section header with teal vertical accent bar (like 2.1, 2.2 in Gemini Fiche)
            sec_y = pdf.get_y()
            pdf.set_fill_color(15, 118, 110)
            pdf.rect(15, sec_y + 1, 1.8, 7, style="F")
            pdf.set_x(19)
            pdf.set_font(font_family, "B", 12)
            pdf.set_text_color(30, 58, 138)  # Deep blue #1E3A8A
            pdf.cell(0, 8, _prep(f"{idx}. {r.get('strategy_name', 'Strategy')}"), ln=True)
            pdf.ln(1)

            # Mint-teal metrics callout box
            comp = r.get("compression_rate_pct")
            faith = r.get("faithfulness_score")
            lat = r.get("latency_s")
            words = r.get("summary_words", 0)
            alert_lbl = "Alerte: Oui" if r.get("hallucination_alert") else "Alerte: Non"
            if ui_lang == "en":
                alert_lbl = "Alert: Yes" if r.get("hallucination_alert") else "Alert: No"
            elif ui_lang == "ar":
                alert_lbl = "تنبيه: نعم" if r.get("hallucination_alert") else "تنبيه: لا"

            stats_line = f"Words: {words}  |  Compression: {comp}%  |  Faithfulness: {faith}/100  |  Latency: {lat}s  |  {alert_lbl}"
            if r.get("rouge1") is not None:
                stats_line += f"  |  ROUGE-1: {r.get('rouge1')}  |  ROUGE-L: {r.get('rougeL')}"

            pdf.set_fill_color(240, 253, 250)  # Mint #F0FDFA
            pdf.set_draw_color(13, 148, 136)  # Teal #0D9488
            pdf.set_text_color(15, 118, 110)
            pdf.set_font(font_family, "B", 8.5)
            pdf.multi_cell(0, 6, _prep(stats_line), border=1, fill=True)
            pdf.ln(3)

            # Structured body parsing (Overview + Key Points bullets)
            summary_txt = r.get("summary", "")
            has_ar = any("\u0600" <= ch <= "\u06FF" for ch in summary_txt)
            body_align = "R" if (has_ar and use_unicode) else "L"

            for raw_line in summary_txt.splitlines():
                line = raw_line.strip()
                if not line:
                    pdf.ln(2)
                    continue

                if line.startswith("**") and line.endswith("**"):
                    heading = line.strip("* ").strip()
                    pdf.set_font(font_family, "B", 10.5)
                    pdf.set_text_color(15, 118, 110)
                    pdf.cell(0, 6, _prep(heading), ln=True, align=body_align)
                elif line.startswith("- ") or line.startswith("• "):
                    bullet_body = line[2:].strip()
                    pdf.set_font(font_family, "", 10)
                    pdf.set_text_color(30, 41, 59)
                    if body_align == "R":
                        pdf.multi_cell(0, 5.5, _prep(f"• {bullet_body}"), align="R")
                    else:
                        pdf.set_x(19)
                        pdf.multi_cell(176, 5.5, _prep(f"• {bullet_body}"), align="L")
                    pdf.ln(1)
                else:
                    pdf.set_font(font_family, "", 10)
                    pdf.set_text_color(30, 41, 59)
                    pdf.multi_cell(0, 5.5, _prep(line), align=body_align)
                    pdf.ln(1)

            pdf.ln(4)

        output = pdf.output(dest="S")
        return bytes(output) if isinstance(output, (bytes, bytearray)) else output.encode("latin-1")

    except ImportError:
        lines = [lbl["title"], lbl["meta"], ""]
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
