"""Streamlit UI for Automated Multi-Document Text Summarization System (Project 2 - N°18)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.faithfulness import audit_faithfulness
from src.feedback import FeedbackEntry, compute_rating_summary, get_feedback_backend
from src.i18n import t
from src.metrics import evaluate_summary
from src.summarizers import (
    AVAILABLE_STRATEGIES,
    format_structured_summary,
    get_llm_secret_status,
    run_summarization,
)
from src.utils import (
    build_json_report,
    build_markdown_report,
    build_pdf_report,
    extract_text_from_upload,
    load_sample_texts,
    merge_documents,
)

st.set_page_config(
    page_title="Automated Text Summarization — NLP/LLMOps",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    defaults = {
        "ui_lang": "fr",
        "source_text": "",
        "reference_text": "",
        "document_label": "custom",
        "results": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_sidebar(samples: list, lang: str) -> dict:
    st.sidebar.title(t(lang, "sidebar_title"))

    llm_status = get_llm_secret_status()
    if llm_status["available"]:
        st.sidebar.success(t(lang, "llm_active", provider=llm_status["provider"].upper()))
    else:
        st.sidebar.info(t(lang, "llm_demo"))

    st.sidebar.subheader(t(lang, "sec_strategies"))
    strategy_ids = list(AVAILABLE_STRATEGIES.keys())
    selected_strategies = st.sidebar.multiselect(
        t(lang, "choose_strategies"),
        options=strategy_ids,
        default=["tfidf", "textrank"],
        format_func=lambda sid: AVAILABLE_STRATEGIES[sid]["name"],
    )

    st.sidebar.subheader(t(lang, "sec_target_lang"))
    target_lang_choice = st.sidebar.selectbox(
        t(lang, "target_lang_label"),
        options=["auto", "fr", "en", "ar"],
        format_func=lambda code: {
            "auto": t(lang, "target_lang_auto"),
            "fr": t(lang, "target_lang_fr"),
            "en": t(lang, "target_lang_en"),
            "ar": t(lang, "target_lang_ar"),
        }[code],
        help=t(lang, "target_lang_help"),
    )

    st.sidebar.subheader(t(lang, "sec_extractive"))
    ext_mode = st.sidebar.radio(
        t(lang, "ext_length_mode"),
        [t(lang, "ext_ratio_opt"), t(lang, "ext_fixed_opt")],
        horizontal=True,
    )
    if ext_mode == t(lang, "ext_ratio_opt"):
        ext_ratio = st.sidebar.slider(t(lang, "ext_ratio_slider"), 0.1, 0.8, 0.35, 0.05)
        ext_sentences = None
    else:
        ext_ratio = 0.35
        ext_sentences = st.sidebar.slider(t(lang, "ext_sents_slider"), 1, 50, 5)

    structured_format = st.sidebar.checkbox(t(lang, "structured_fmt"), value=True)

    st.sidebar.subheader(t(lang, "sec_generative"))
    max_new_tokens = st.sidebar.slider(t(lang, "max_tokens"), 60, 600, 220, 20)
    min_length = st.sidebar.slider(t(lang, "min_tokens"), 20, 120, 40, 5)
    enable_map_reduce = st.sidebar.checkbox(t(lang, "enable_mr"), value=True)
    chunk_words = st.sidebar.slider(t(lang, "chunk_words"), 150, 600, 350, 25)
    overlap_words = st.sidebar.slider(t(lang, "overlap_words"), 0, 120, 50, 10)

    st.sidebar.subheader(t(lang, "sec_eval"))
    include_bertscore = st.sidebar.checkbox(
        t(lang, "enable_bert"),
        value=False,
        help=t(lang, "enable_bert_help"),
    )
    eval_lang = st.sidebar.selectbox(
        "BERTScore lang",
        options=["fr", "en", "ar"],
        index={"fr": 0, "en": 1, "ar": 2}.get(lang, 0),
    )

    return {
        "selected_strategies": selected_strategies,
        "target_language": target_lang_choice,
        "ext_ratio": ext_ratio,
        "ext_sentences": ext_sentences,
        "structured_format": structured_format,
        "max_new_tokens": max_new_tokens,
        "min_length": min_length,
        "enable_map_reduce": enable_map_reduce,
        "chunk_words": chunk_words,
        "overlap_words": overlap_words,
        "include_bertscore": include_bertscore,
        "eval_lang": eval_lang,
        "samples": samples,
    }


def _render_input_section(samples: list, lang: str) -> None:
    col_left, col_right = st.columns([2, 1])

    with col_right:
        st.markdown(f"**{t(lang, 'sample_header')}**")
        custom_lbl = t(lang, "sample_custom")
        sample_titles = [custom_lbl] + [s["title"] for s in samples]
        chosen = st.selectbox(t(lang, "sample_select"), options=sample_titles)
        if chosen != custom_lbl:
            sample = next(s for s in samples if s["title"] == chosen)
            if st.button(t(lang, "sample_load_btn"), use_container_width=True):
                st.session_state["source_text"] = sample["text"]
                st.session_state["reference_text"] = sample.get("reference", "")
                st.session_state["document_label"] = sample["id"]
                st.rerun()

        uploaded_files = st.file_uploader(
            t(lang, "upload_label"),
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button(t(lang, "extract_btn"), use_container_width=True):
            docs = []
            for f in uploaded_files:
                txt, err = extract_text_from_upload(f)
                if err:
                    st.error(err)
                elif txt:
                    docs.append((f.name, txt))
            if docs:
                st.session_state["source_text"] = merge_documents(docs)
                st.session_state["document_label"] = ", ".join(name for name, _ in docs)
                st.success(f"{len(docs)} doc(s) ({len(st.session_state['source_text'].split())} words)")

    with col_left:
        st.session_state["source_text"] = st.text_area(
            t(lang, "source_label"),
            value=st.session_state["source_text"],
            height=220,
            placeholder=t(lang, "source_placeholder"),
        )
        st.session_state["reference_text"] = st.text_area(
            t(lang, "ref_label"),
            value=st.session_state["reference_text"],
            height=90,
            placeholder=t(lang, "ref_placeholder"),
        )


def _execute_pipeline(cfg: dict) -> None:
    lang = st.session_state["ui_lang"]
    source_text = st.session_state["source_text"].strip()
    reference_text = st.session_state["reference_text"].strip()
    selected = cfg["selected_strategies"]

    if not source_text:
        st.warning(t(lang, "warn_no_source"))
        return
    if not selected:
        st.warning(t(lang, "warn_no_strategy"))
        return

    progress_bar = st.progress(0.0, text="...")
    status_box = st.empty()
    records = []
    total = len(selected)

    for idx, sid in enumerate(selected):
        base_frac = idx / total
        span = 1.0 / total

        def _on_prog(frac: float, msg: str, _base: float = base_frac, _span: float = span) -> None:
            overall = min(0.99, _base + frac * _span)
            progress_bar.progress(overall, text=msg)
            status_box.caption(msg)

        res = run_summarization(
            source_text,
            sid,
            extractive_sentences=cfg["ext_sentences"],
            extractive_ratio=cfg["ext_ratio"],
            max_new_tokens=cfg["max_new_tokens"],
            min_length=cfg["min_length"],
            enable_map_reduce=cfg["enable_map_reduce"],
            chunk_words=cfg["chunk_words"],
            overlap_words=cfg["overlap_words"],
            target_language=cfg["target_language"],
            on_progress=_on_prog,
        )

        raw_summary = res.summary
        display_summary = raw_summary
        if res.ok and cfg["structured_format"] and "**" not in raw_summary:
            out_lang = res.metadata.get("target_lang")
            if out_lang not in ("fr", "en", "ar"):
                out_lang = res.metadata.get("source_lang", lang)
            display_summary = format_structured_summary(raw_summary, lang=out_lang)

        record = {
            "strategy_id": res.strategy_id,
            "strategy_name": res.strategy_name,
            "summary": display_summary,
            "raw_summary": raw_summary,
            "latency_s": res.latency_s,
            "num_chunks": res.num_chunks,
            "used_map_reduce": res.used_map_reduce,
            "error": res.error,
            "warnings": res.warnings,
            "metadata": res.metadata,
        }

        if res.ok:
            eval_metrics = evaluate_summary(
                source_text,
                raw_summary,
                reference_text=reference_text,
                include_bertscore=cfg["include_bertscore"],
                lang=cfg["eval_lang"],
            )
            audit_target = res.metadata.get("pre_translation_summary") or raw_summary
            faith_audit = audit_faithfulness(source_text, audit_target)
            record.update(eval_metrics)
            record.update(faith_audit)
        else:
            record.update(
                {
                    "summary_words": 0,
                    "compression_rate_pct": None,
                    "rouge1": None,
                    "rouge2": None,
                    "rougeL": None,
                    "bleu": None,
                    "bertscore_f1": None,
                    "faithfulness_score": None,
                    "hallucination_alert": False,
                }
            )

        records.append(record)

    progress_bar.progress(1.0, text="Done")
    status_box.empty()
    st.session_state["results"] = records


def _render_export_buttons(records: list, key_prefix: str, lang: str) -> None:
    if not records:
        return
    source_text = st.session_state["source_text"]
    reference_text = st.session_state["reference_text"]

    clean_records = [{k: v for k, v in r.items() if k != "highlighted_html"} for r in records]
    json_str = build_json_report(source_text, reference_text, clean_records, ui_lang=lang)
    md_str = build_markdown_report(source_text, reference_text, clean_records, ui_lang=lang)
    pdf_bytes = build_pdf_report(source_text, reference_text, clean_records, ui_lang=lang)

    c1, c2, c3, _ = st.columns([1, 1, 1.2, 2])
    with c1:
        st.download_button(
            t(lang, "export_json"),
            data=json_str,
            file_name="summarization_report.json",
            mime="application/json",
            key=f"{key_prefix}_download_json",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            t(lang, "export_md"),
            data=md_str,
            file_name="summarization_report.md",
            mime="text/markdown",
            key=f"{key_prefix}_download_md",
            use_container_width=True,
        )
    with c3:
        st.download_button(
            t(lang, "export_pdf"),
            data=pdf_bytes,
            file_name="summarization_report.pdf",
            mime="application/pdf",
            key=f"{key_prefix}_download_pdf",
            use_container_width=True,
        )


def _render_tab_playground(cfg: dict, lang: str) -> None:
    _render_input_section(cfg["samples"], lang)

    if st.button(t(lang, "run_btn"), type="primary", use_container_width=True):
        _execute_pipeline(cfg)

    records = st.session_state.get("results", [])
    if not records:
        st.info(t(lang, "info_start"))
        return

    st.subheader(t(lang, "comp_table_title"))
    table_rows = []
    for r in records:
        table_rows.append(
            {
                "Strategy": r["strategy_name"],
                "Status": "✅ OK" if not r.get("error") else "⚠️ Error",
                "Latency (s)": r["latency_s"],
                "Chunks": f"{r['num_chunks']} ({'MR' if r['used_map_reduce'] else 'Direct'})",
                "Words": r.get("summary_words", 0),
                "Compression (%)": r.get("compression_rate_pct"),
                "Faithfulness (/100)": r.get("faithfulness_score"),
                "Alert": "⚠️" if r.get("hallucination_alert") else "✅",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.subheader(t(lang, "side_by_side_title"))
    cols = st.columns(min(len(records), 3))
    for idx, r in enumerate(records):
        with cols[idx % len(cols)]:
            st.markdown(f"#### {r['strategy_name']}")
            st.caption(f"⏱️ {r['latency_s']}s · 🧩 {r['num_chunks']} chunk(s)")
            for w in r.get("warnings") or []:
                st.warning(w)
            if r.get("error"):
                st.error(r["error"])
            else:
                st.write(r["summary"])

    st.divider()
    _render_export_buttons(records, key_prefix="playground", lang=lang)


def _render_tab_evaluation(lang: str) -> None:
    records = [r for r in st.session_state.get("results", []) if not r.get("error")]
    if not records:
        st.info(t(lang, "need_run_first"))
        return

    has_ref = bool(st.session_state.get("reference_text", "").strip())
    if not has_ref:
        st.warning(t(lang, "no_ref_warning"))

    rows = [
        {
            "Strategy": r["strategy_name"],
            "ROUGE-1": r.get("rouge1"),
            "ROUGE-2": r.get("rouge2"),
            "ROUGE-L": r.get("rougeL"),
            "BLEU": r.get("bleu"),
            "BERTScore F1": r.get("bertscore_f1"),
            "BERTScore": r.get("bertscore_status", "-"),
            "Compression (%)": r.get("compression_rate_pct"),
            "Word Ratio": r.get("word_ratio"),
            "Sentence Ratio": r.get("sentence_ratio"),
            "Latency (s)": r.get("latency_s"),
        }
        for r in records
    ]
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    if has_ref:
        st.subheader(t(lang, "visual_comp"))
        chart_df = df.set_index("Strategy")[["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU"]].dropna(how="all")
        if not chart_df.empty:
            st.bar_chart(chart_df)

    st.divider()
    _render_export_buttons(st.session_state.get("results", []), key_prefix="evaluation", lang=lang)


def _render_tab_faithfulness(lang: str) -> None:
    records = [r for r in st.session_state.get("results", []) if not r.get("error")]
    if not records:
        st.info(t(lang, "need_run_first"))
        return

    st.subheader(t(lang, "audit_overview"))
    overview_rows = [
        {
            "Strategy": r["strategy_name"],
            "Faithfulness (/100)": r.get("faithfulness_score"),
            "Lexical Overlap (%)": r.get("lexical_overlap_pct"),
            "Bigram Overlap (%)": r.get("bigram_overlap_pct"),
            "Entity Overlap (%)": r.get("entity_overlap_pct"),
            "Ungrounded Numbers": len(r.get("ungrounded_numbers") or []),
            "Ungrounded Dates": len(r.get("ungrounded_dates") or []),
            "Ungrounded Entities": len(r.get("ungrounded_entities") or []),
            "Alert": "⚠️" if r.get("hallucination_alert") else "✅",
        }
        for r in records
    ]
    st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

    st.subheader(t(lang, "audit_detail"))
    selected_name = st.selectbox(t(lang, "audit_select"), options=[r["strategy_name"] for r in records])
    target = next(r for r in records if r["strategy_name"] == selected_name)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Faithfulness", f"{target.get('faithfulness_score', 0)} / 100")
    m2.metric("Lexical Overlap", f"{target.get('lexical_overlap_pct', 0)}%")
    m3.metric("Compression", f"{target.get('compression_rate_pct', 0)}%")
    m4.metric("Words", f"{target.get('source_words', 0)} → {target.get('summary_words', 0)}")

    if target.get("hallucination_alert"):
        st.error(t(lang, "audit_alert_err"))
    else:
        st.success(t(lang, "audit_alert_ok"))

    none_lbl = t(lang, "none_label")
    nums = target.get("ungrounded_numbers") or []
    dates = target.get("ungrounded_dates") or []
    ents = target.get("ungrounded_entities") or []

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**{t(lang, 'ungrounded_nums')}** {', '.join(map(str, nums)) if nums else none_lbl}")
    c2.markdown(f"**{t(lang, 'ungrounded_dates')}** {', '.join(map(str, dates)) if dates else none_lbl}")
    c3.markdown(f"**{t(lang, 'ungrounded_ents')}** {', '.join(map(str, ents)) if ents else none_lbl}")

    st.markdown(f"**{t(lang, 'highlight_title')}**")
    st.markdown(target.get("highlighted_html", ""), unsafe_allow_html=True)


def _render_google_play_ratings(lang: str, history: list) -> None:
    """Render a Google Play-style star rating summary without exposing private user comments."""
    stats = compute_rating_summary(history)
    total = stats["total_reviews"]
    avg = stats["average_stars"]
    dist = stats["distribution"]

    st.subheader(t(lang, "fb_ratings_title"))
    col_score, col_bars = st.columns([1, 2.5])

    with col_score:
        filled = int(round(avg)) if total > 0 else 0
        stars_str = "★" * filled + "☆" * (5 - filled)
        score_display = f"{avg:.1f}" if total > 0 else "—"
        st.markdown(
            f"<div style='text-align:center;padding:12px;border-radius:10px;background:#F8FAFC;border:1px solid #E2E8F0;'>"
            f"<div style='font-size:2.6rem;font-weight:700;color:#0F172A;line-height:1.1;'>{score_display}</div>"
            f"<div style='font-size:1.3rem;color:#F59E0B;margin:4px 0;'>{stars_str}</div>"
            f"<div style='font-size:0.85rem;color:#64748B;'>{total} {t(lang, 'fb_reviews_count')}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_bars:
        for star in (5, 4, 3, 2, 1):
            count = dist[star]
            ratio = (count / total) if total > 0 else 0.0
            b1, b2, b3 = st.columns([0.8, 5, 0.8])
            b1.markdown(f"**{star} ★**")
            b2.progress(ratio)
            b3.caption(str(count))


def _render_tab_feedback(lang: str) -> None:
    backend = get_feedback_backend()
    history = backend.load_all()
    _render_google_play_ratings(lang, history)
    st.divider()

    records = [r for r in st.session_state.get("results", []) if not r.get("error")]
    st.subheader(t(lang, "fb_title"))
    st.caption(t(lang, "fb_privacy_note"))

    strategy_options = (
        [r["strategy_name"] for r in records]
        if records
        else [v["name"] for v in AVAILABLE_STRATEGIES.values()]
    )

    star_options = [5, 4, 3, 2, 1]
    with st.form("feedback_form", clear_on_submit=True):
        chosen_name = st.selectbox(t(lang, "fb_strategy"), options=strategy_options)
        overall_stars = st.radio(
            t(lang, "fb_stars"),
            options=star_options,
            format_func=lambda s: f"{'★' * s}{'☆' * (5 - s)} ({s}/5)",
            horizontal=True,
        )

        c1, c2, c3 = st.columns(3)
        faith_rating = c1.slider(t(lang, "fb_faith"), 1, 5, 4)
        conc_rating = c2.slider(t(lang, "fb_conc"), 1, 5, 4)
        flu_rating = c3.slider(t(lang, "fb_flu"), 1, 5, 4)

        yes_lbl, no_lbl = t(lang, "yes"), t(lang, "no")
        hallucination_flag = st.radio(t(lang, "fb_hallu"), options=[no_lbl, yes_lbl], horizontal=True)
        comment = st.text_area(t(lang, "fb_comment"), placeholder=t(lang, "fb_comment_ph"))
        submitted = st.form_submit_button(t(lang, "fb_submit"), type="primary")

        if submitted:
            matched = next((r for r in records if r["strategy_name"] == chosen_name), None)
            sid = (
                matched["strategy_id"]
                if matched
                else next((k for k, v in AVAILABLE_STRATEGIES.items() if v["name"] == chosen_name), "custom")
            )
            entry = FeedbackEntry(
                strategy_id=sid,
                strategy_name=chosen_name,
                overall_stars=overall_stars,
                faithfulness_rating=faith_rating,
                concision_rating=conc_rating,
                fluency_rating=flu_rating,
                hallucination_detected=(hallucination_flag == yes_lbl),
                comment=comment.strip(),
                source_words=len(st.session_state.get("source_text", "").split()),
                summary_words=matched.get("summary_words", 0) if matched else 0,
                document_label=st.session_state.get("document_label", "custom"),
            )
            backend.save(entry)
            stars_visual = "★" * overall_stars + "☆" * (5 - overall_stars)
            st.success(t(lang, "fb_thanks", stars=stars_visual))
            st.rerun()


def main() -> None:
    _init_session_state()
    samples = load_sample_texts()

    # Top bar with title and multilingual UI switcher (FR / EN / AR)
    hdr_col, lang_col = st.columns([3.5, 1.5])
    with lang_col:
        lang_labels = {"fr": "Français", "en": "English", "ar": "العربية"}
        label_to_code = {v: k for k, v in lang_labels.items()}
        chosen_ui = st.radio(
            "🌐 Language / Langue / اللغة",
            options=list(lang_labels.values()),
            index=["fr", "en", "ar"].index(st.session_state["ui_lang"])
            if st.session_state["ui_lang"] in ("fr", "en", "ar")
            else 0,
            horizontal=True,
        )
        st.session_state["ui_lang"] = label_to_code[chosen_ui]

    lang = st.session_state["ui_lang"]
    if lang == "ar":
        st.markdown(
            "<style>.main .block-container, textarea { direction: rtl; text-align: right; }</style>",
            unsafe_allow_html=True,
        )
    with hdr_col:
        st.title(t(lang, "app_title"))
        st.caption(t(lang, "app_caption"))

    cfg = _render_sidebar(samples, lang)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            t(lang, "tab_playground"),
            t(lang, "tab_eval"),
            t(lang, "tab_audit"),
            t(lang, "tab_feedback"),
        ]
    )

    with tab1:
        _render_tab_playground(cfg, lang)
    with tab2:
        _render_tab_evaluation(lang)
    with tab3:
        _render_tab_faithfulness(lang)
    with tab4:
        _render_tab_feedback(lang)


if __name__ == "__main__":
    main()
