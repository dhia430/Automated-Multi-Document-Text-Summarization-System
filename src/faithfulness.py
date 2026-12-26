"""Factual faithfulness & anti-hallucination audit (lexical/entity overlap + heuristics)."""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Set

from src.summarizers import STOPWORDS_FR_EN, split_sentences

_MONTHS_PATTERN = (
    r"(?:janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
    r"septembre|octobre|novembre|décembre|decembre|"
    r"january|february|march|april|may|june|july|august|"
    r"september|october|november|december)"
)

_NUMBER_RE = re.compile(r"\b\d+(?:[.,\s]\d+)*(?:\s?%|\s?(?:€|\$|GW|MW|km|ms|tokens?))?\b", re.IGNORECASE)
_DATE_RE = re.compile(
    rf"\b(?:\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}|\d{{1,2}}\s+{_MONTHS_PATTERN}(?:\s+\d{{4}})?|{_MONTHS_PATTERN}\s+\d{{4}}|(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_PROPER_NOUN_RE = re.compile(
    r"\b(?:[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'-]{2,}(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'-]{2,})*|[A-Z]{2,}(?:-[A-Z0-9]+)*)\b"
)


def _content_tokens(text: str) -> List[str]:
    tokens = re.findall(r"[\u0600-\u06FFa-zà-öø-ÿ0-9]{2,}", text.lower())
    return [t for t in tokens if t not in STOPWORDS_FR_EN]


def _normalize_number(token: str) -> str:
    # Keep digits and decimal separator normalized so "1,500" matches "1 500" or "1500"
    cleaned = re.sub(r"\s+", "", token.lower())
    cleaned = cleaned.replace(",", ".")
    digits_only = re.sub(r"[^0-9.]", "", cleaned)
    return digits_only or cleaned


def _extract_numbers(text: str) -> Set[str]:
    found = set()
    for match in _NUMBER_RE.findall(text):
        norm = _normalize_number(match)
        if norm and any(ch.isdigit() for ch in norm):
            found.add(norm)
    return found


def _extract_dates(text: str) -> Set[str]:
    return {re.sub(r"\s+", " ", m.lower().strip()) for m in _DATE_RE.findall(text)}


def _extract_entities(text: str) -> Set[str]:
    """Extract candidate proper nouns & acronyms, filtering out sentence-start stopwords."""
    entities: Set[str] = set()
    for sent in split_sentences(text):
        matches = list(_PROPER_NOUN_RE.finditer(sent))
        for idx, match in enumerate(matches):
            cand = match.group(0).strip()
            # Skip single capitalized word at the very start of a sentence if it is a common stopword
            if match.start() == 0 and " " not in cand and cand.lower() in STOPWORDS_FR_EN:
                continue
            if len(cand) >= 2:
                entities.add(cand)
    return entities


def _entity_in_source(entity: str, source_lower: str, source_entities_lower: Set[str]) -> bool:
    ent_lower = entity.lower()
    if ent_lower in source_entities_lower:
        return True
    # Substring check for multi-word names or inflection
    return re.search(rf"\b{re.escape(ent_lower)}\b", source_lower) is not None


def audit_faithfulness(source_text: str, summary_text: str) -> Dict[str, Any]:
    """Evaluate factual grounding of summary against source and flag potential hallucinations."""
    if not source_text.strip() or not summary_text.strip():
        return {
            "faithfulness_score": 0.0,
            "lexical_overlap_pct": 0.0,
            "bigram_overlap_pct": 0.0,
            "entity_overlap_pct": 100.0,
            "ungrounded_numbers": [],
            "ungrounded_dates": [],
            "ungrounded_entities": [],
            "hallucination_alert": False,
            "sentence_audits": [],
            "highlighted_html": "",
        }

    src_tokens = set(_content_tokens(source_text))
    sum_tokens = _content_tokens(summary_text)
    sum_token_set = set(sum_tokens)

    lexical_overlap = (
        len(sum_token_set & src_tokens) / len(sum_token_set) * 100.0 if sum_token_set else 0.0
    )

    src_bigrams = set(zip(_content_tokens(source_text), _content_tokens(source_text)[1:]))
    sum_bigrams = list(zip(sum_tokens, sum_tokens[1:]))
    bigram_overlap = (
        len(set(sum_bigrams) & src_bigrams) / len(set(sum_bigrams)) * 100.0 if sum_bigrams else lexical_overlap
    )

    src_numbers = _extract_numbers(source_text)
    src_dates = _extract_dates(source_text)
    src_entities = _extract_entities(source_text)
    src_entities_lower = {e.lower() for e in src_entities}
    source_lower = source_text.lower()

    sum_numbers = _extract_numbers(summary_text)
    sum_dates = _extract_dates(summary_text)
    sum_entities = _extract_entities(summary_text)

    ungrounded_numbers = sorted(n for n in sum_numbers if n not in src_numbers)
    ungrounded_dates = sorted(d for d in sum_dates if d not in src_dates)
    ungrounded_entities = sorted(
        e for e in sum_entities if not _entity_in_source(e, source_lower, src_entities_lower)
    )

    entity_overlap = (
        (len(sum_entities) - len(ungrounded_entities)) / len(sum_entities) * 100.0
        if sum_entities
        else 100.0
    )

    # Penalty for ungrounded numbers/dates/entities
    num_penalty = min(30.0, len(ungrounded_numbers) * 10.0 + len(ungrounded_dates) * 10.0)
    ent_penalty = min(20.0, len(ungrounded_entities) * 5.0)
    raw_score = 0.55 * lexical_overlap + 0.25 * bigram_overlap + 0.20 * entity_overlap - num_penalty - ent_penalty
    faithfulness_score = round(max(0.0, min(100.0, raw_score)), 1)

    sentence_audits: List[Dict[str, Any]] = []
    html_parts: List[str] = []

    for sent in split_sentences(summary_text):
        s_tokens = set(_content_tokens(sent))
        s_overlap = (len(s_tokens & src_tokens) / len(s_tokens) * 100.0) if s_tokens else 100.0

        s_bad_nums = sorted(n for n in _extract_numbers(sent) if n not in src_numbers)
        s_bad_dates = sorted(d for d in _extract_dates(sent) if d not in src_dates)
        s_bad_ents = sorted(
            e for e in _extract_entities(sent) if not _entity_in_source(e, source_lower, src_entities_lower)
        )

        issues = s_bad_nums + s_bad_dates + s_bad_ents
        if s_bad_nums or s_bad_dates or (s_bad_ents and s_overlap < 55.0) or s_overlap < 35.0:
            risk = "high"
            bg, border = "#FEE2E2", "#EF4444"
        elif s_bad_ents or s_overlap < 55.0:
            risk = "medium"
            bg, border = "#FEF3C7", "#F59E0B"
        else:
            risk = "low"
            bg, border = "#ECFDF5", "#10B981"

        sentence_audits.append(
            {
                "sentence": sent,
                "lexical_overlap_pct": round(s_overlap, 1),
                "ungrounded_items": issues,
                "risk": risk,
            }
        )

        escaped = html.escape(sent)
        badge = ""
        if issues:
            badge_text = html.escape(", ".join(issues))
            badge = (
                f" <span style='font-size:0.78em;padding:1px 6px;border-radius:4px;"
                f"background:{border};color:#fff;margin-left:6px;'>⚠ {badge_text}</span>"
            )
        html_parts.append(
            f"<div style='background:{bg};border-left:4px solid {border};padding:8px 12px;"
            f"margin-bottom:6px;border-radius:4px;color:#0F172A;'>"
            f"{escaped}{badge}"
            f"<div style='font-size:0.75em;color:#475569;margin-top:2px;'>"
            f"Ancrage lexical : {round(s_overlap, 1)}% · Risque : {risk.upper()}"
            f"</div></div>"
        )

    hallucination_alert = bool(
        ungrounded_numbers or ungrounded_dates or len(ungrounded_entities) > 0 or faithfulness_score < 45.0
    )

    return {
        "faithfulness_score": faithfulness_score,
        "lexical_overlap_pct": round(lexical_overlap, 1),
        "bigram_overlap_pct": round(bigram_overlap, 1),
        "entity_overlap_pct": round(entity_overlap, 1),
        "ungrounded_numbers": ungrounded_numbers,
        "ungrounded_dates": ungrounded_dates,
        "ungrounded_entities": ungrounded_entities,
        "hallucination_alert": hallucination_alert,
        "sentence_audits": sentence_audits,
        "highlighted_html": "\n".join(html_parts),
    }
