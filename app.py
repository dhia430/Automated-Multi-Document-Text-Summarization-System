"""Streamlit UI for Automated Multi-Document Text Summarization System (Project 2 - N°18)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.faithfulness import audit_faithfulness
from src.feedback import FeedbackEntry, get_feedback_backend
from src.metrics import evaluate_summary
from src.summarizers import AVAILABLE_STRATEGIES, get_llm_secret_status, run_summarization
from src.utils import (
    build_json_report,
    build_markdown_report,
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
        "source_text": "",
        "reference_text": "",
        "document_label": "custom",
        "results": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_sidebar(samples: list) -> dict:
    st.sidebar.title("⚙️ Configuration NLP")

    # LLM API status indicator (never hardcodes keys)
    llm_status = get_llm_secret_status()
    if llm_status["available"]:
        st.sidebar.success(f"LLM API actif : {llm_status['provider'].upper()} (via st.secrets)")
    else:
        st.sidebar.info("Mode Démo sans clé API : modèles extractifs & Hugging Face disponibles.")

    st.sidebar.subheader("1. Stratégies à comparer")
    strategy_ids = list(AVAILABLE_STRATEGIES.keys())
    selected_strategies = st.sidebar.multiselect(
        "Choisir une ou plusieurs stratégies",
        options=strategy_ids,
        default=["tfidf", "textrank"],
        format_func=lambda sid: AVAILABLE_STRATEGIES[sid]["name"],
    )

    st.sidebar.subheader("2. Paramètres Extractifs")
    ext_mode = st.sidebar.radio("Longueur extractive", ["Ratio (%)", "Nombre fixe de phrases"], horizontal=True)
    if ext_mode == "Ratio (%)":
        ext_ratio = st.sidebar.slider("Ratio de phrases conservées", 0.1, 0.7, 0.3, 0.05)
        ext_sentences = None
    else:
        ext_ratio = 0.3
        ext_sentences = st.sidebar.slider("Nombre de phrases", 1, 10, 3)

    st.sidebar.subheader("3. Paramètres Génératifs & Map-Reduce")
    max_new_tokens = st.sidebar.slider("Longueur max (tokens)", 60, 350, 160, 10)
    min_length = st.sidebar.slider("Longueur min (tokens)", 20, 120, 40, 5)
    enable_map_reduce = st.sidebar.checkbox("Activer Chunking Map-Reduce (textes longs)", value=True)
    chunk_words = st.sidebar.slider("Taille de chunk (mots)", 150, 600, 350, 25)
    overlap_words = st.sidebar.slider("Chevauchement / overlap (mots)", 0, 120, 50, 10)

    st.sidebar.subheader("4. Évaluation Automatique")
    include_bertscore = st.sidebar.checkbox(
        "Calculer BERTScore (nécessite téléchargement modèle)",
        value=False,
        help="Désactivé par défaut pour des benchmarks rapides sur CPU.",
    )
    eval_lang = st.sidebar.selectbox("Langue BERTScore", options=["fr", "en"], index=0)

    return {
        "selected_strategies": selected_strategies,
        "ext_ratio": ext_ratio,
        "ext_sentences": ext_sentences,
        "max_new_tokens": max_new_tokens,
        "min_length": min_length,
        "enable_map_reduce": enable_map_reduce,
        "chunk_words": chunk_words,
        "overlap_words": overlap_words,
        "include_bertscore": include_bertscore,
        "eval_lang": eval_lang,
        "samples": samples,
    }


def _render_input_section(samples: list) -> None:
    col_left, col_right = st.columns([2, 1])

    with col_right:
        st.markdown("**Jeu de textes tests (FR/EN)**")
        sample_titles = ["-- Texte personnalisé --"] + [s["title"] for s in samples]
        chosen = st.selectbox("Charger un exemple", options=sample_titles)
        if chosen != "-- Texte personnalisé --":
            sample = next(s for s in samples if s["title"] == chosen)
            if st.button("Charger cet exemple", use_container_width=True):
                st.session_state["source_text"] = sample["text"]
                st.session_state["reference_text"] = sample.get("reference", "")
                st.session_state["document_label"] = sample["id"]
                st.rerun()

        uploaded_files = st.file_uploader(
            "Ou importer .txt / .pdf (mono ou multi-documents)",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Extraire le texte des fichiers", use_container_width=True):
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
                st.success(f"{len(docs)} document(s) chargé(s) ({len(st.session_state['source_text'].split())} mots).")

    with col_left:
        st.session_state["source_text"] = st.text_area(
            "Texte source à résumer",
            value=st.session_state["source_text"],
            height=220,
            placeholder="Collez un article, un rapport technique ou importez un fichier .txt/.pdf...",
        )
        st.session_state["reference_text"] = st.text_area(
            "Résumé de référence (optionnel — requis pour ROUGE / BLEU / BERTScore)",
            value=st.session_state["reference_text"],
            height=90,
            placeholder="Collez un résumé de référence pour activer l'évaluation automatique...",
        )


def _execute_pipeline(cfg: dict) -> None:
    source_text = st.session_state["source_text"].strip()
    reference_text = st.session_state["reference_text"].strip()
    selected = cfg["selected_strategies"]

    if not source_text:
        st.warning("Veuillez saisir ou importer un texte source avant de lancer le résumé.")
        return
    if not selected:
        st.warning("Sélectionnez au moins une stratégie dans la barre latérale.")
        return

    progress_bar = st.progress(0.0, text="Initialisation du pipeline...")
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
            on_progress=_on_prog,
        )

        record = {
            "strategy_id": res.strategy_id,
            "strategy_name": res.strategy_name,
            "summary": res.summary,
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
                res.summary,
                reference_text=reference_text,
                include_bertscore=cfg["include_bertscore"],
                lang=cfg["eval_lang"],
            )
            faith_audit = audit_faithfulness(source_text, res.summary)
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

    progress_bar.progress(1.0, text="Comparaison terminée.")
    status_box.empty()
    st.session_state["results"] = records


def _render_export_buttons(records: list, key_prefix: str = "default") -> None:
    if not records:
        return
    source_text = st.session_state["source_text"]
    reference_text = st.session_state["reference_text"]

    # Strip large HTML field from JSON export for readability
    clean_records = [{k: v for k, v in r.items() if k != "highlighted_html"} for r in records]
    json_str = build_json_report(source_text, reference_text, clean_records)
    md_str = build_markdown_report(source_text, reference_text, clean_records)

    c1, c2, _ = st.columns([1, 1, 3])
    with c1:
        st.download_button(
            "⬇️ Exporter Rapport JSON",
            data=json_str,
            file_name="summarization_report.json",
            mime="application/json",
            key=f"{key_prefix}_download_json",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "⬇️ Exporter Rapport Markdown",
            data=md_str,
            file_name="summarization_report.md",
            mime="text/markdown",
            key=f"{key_prefix}_download_md",
            use_container_width=True,
        )


def _render_tab_playground(cfg: dict) -> None:
    _render_input_section(cfg["samples"])

    if st.button("🚀 Lancer la comparaison", type="primary", use_container_width=True):
        _execute_pipeline(cfg)

    records = st.session_state.get("results", [])
    if not records:
        st.info("Chargez un texte exemple ou collez votre texte, puis cliquez sur **Lancer la comparaison**.")
        return

    st.subheader("Tableau comparatif synthétique")
    table_rows = []
    for r in records:
        table_rows.append(
            {
                "Stratégie": r["strategy_name"],
                "Statut": "✅ OK" if not r.get("error") else "⚠️ Indisponible/Erreur",
                "Latence (s)": r["latency_s"],
                "Chunks (Map-Reduce)": f"{r['num_chunks']} ({'Oui' if r['used_map_reduce'] else 'Non'})",
                "Mots résumé": r.get("summary_words", 0),
                "Compression (%)": r.get("compression_rate_pct"),
                "Fidélité (%)": r.get("faithfulness_score"),
                "Alerte Hallucination": "⚠️ Oui" if r.get("hallucination_alert") else "Non",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.subheader("Résumés côte à côte")
    cols = st.columns(min(len(records), 3))
    for idx, r in enumerate(records):
        with cols[idx % len(cols)]:
            st.markdown(f"#### {r['strategy_name']}")
            st.caption(f"⏱️ {r['latency_s']}s · 🧩 {r['num_chunks']} chunk(s)")
            if r.get("error"):
                st.error(r["error"])
            else:
                st.write(r["summary"])

    st.divider()
    _render_export_buttons(records, key_prefix="playground")


def _render_tab_evaluation() -> None:
    records = [r for r in st.session_state.get("results", []) if not r.get("error")]
    if not records:
        st.info("Exécutez d'abord au moins une stratégie dans l'onglet **Playground & Comparaison**.")
        return

    has_ref = bool(st.session_state.get("reference_text", "").strip())
    if not has_ref:
        st.warning(
            "Aucun résumé de référence fourni : les métriques ROUGE, BLEU et BERTScore sont désactivées. "
            "Les ratios de concision et temps de latence restent disponibles ci-dessous."
        )

    rows = []
    for r in records:
        rows.append(
            {
                "Stratégie": r["strategy_name"],
                "ROUGE-1": r.get("rouge1"),
                "ROUGE-2": r.get("rouge2"),
                "ROUGE-L": r.get("rougeL"),
                "BLEU": r.get("bleu"),
                "BERTScore F1": r.get("bertscore_f1"),
                "BERTScore Statut": r.get("bertscore_status", "-"),
                "Compression (%)": r.get("compression_rate_pct"),
                "Ratio Mots": r.get("word_ratio"),
                "Ratio Phrases": r.get("sentence_ratio"),
                "Latence (s)": r.get("latency_s"),
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    if has_ref:
        st.subheader("Comparaison visuelle des scores")
        chart_df = df.set_index("Stratégie")[["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU"]].dropna(how="all")
        if not chart_df.empty:
            st.bar_chart(chart_df)

    st.divider()
    _render_export_buttons(st.session_state.get("results", []), key_prefix="evaluation")


def _render_tab_faithfulness() -> None:
    records = [r for r in st.session_state.get("results", []) if not r.get("error")]
    if not records:
        st.info("Exécutez d'abord au moins une stratégie dans l'onglet **Playground & Comparaison**.")
        return

    st.subheader("Vue d'ensemble Fidélité & Concision")
    overview_rows = [
        {
            "Stratégie": r["strategy_name"],
            "Score Fidélité (/100)": r.get("faithfulness_score"),
            "Chevauchement Lexical (%)": r.get("lexical_overlap_pct"),
            "Chevauchement Bigrammes (%)": r.get("bigram_overlap_pct"),
            "Ancrage Entités (%)": r.get("entity_overlap_pct"),
            "Chiffres absents": len(r.get("ungrounded_numbers", [])),
            "Dates absentes": len(r.get("ungrounded_dates", [])),
            "Entités absentes": len(r.get("ungrounded_entities", [])),
            "Alerte": "⚠️ Risque" if r.get("hallucination_alert") else "✅ Sain",
        }
        for r in records
    ]
    st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

    st.subheader("Inspection détaillée par stratégie")
    selected_name = st.selectbox(
        "Stratégie à inspecter",
        options=[r["strategy_name"] for r in records],
    )
    target = next(r for r in records if r["strategy_name"] == selected_name)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Score Fidélité", f"{target.get('faithfulness_score', 0)} / 100")
    m2.metric("Ancrage Lexical", f"{target.get('lexical_overlap_pct', 0)}%")
    m3.metric("Compression", f"{target.get('compression_rate_pct', 0)}%")
    m4.metric("Mots (Source → Résumé)", f"{target.get('source_words', 0)} → {target.get('summary_words', 0)}")

    if target.get("hallucination_alert"):
        st.error(
            "⚠️ Alerte hallucination potentielle : certains chiffres, dates ou noms propres du résumé "
            "n'ont pas été retrouvés dans le texte source."
        )
    else:
        st.success("✅ Aucun élément factuel suspect détecté par les heuristiques.")

    c1, c2, c3 = st.columns(3)
    c1.write("**Chiffres non ancrés :**", target.get("ungrounded_numbers") or "Aucun")
    c2.write("**Dates non ancrées :**", target.get("ungrounded_dates") or "Aucune")
    c3.write("**Entités non ancrées :**", target.get("ungrounded_entities") or "Aucune")

    st.markdown("**Surlignage des phrases à risque**")
    st.markdown(target.get("highlighted_html", ""), unsafe_allow_html=True)


def _render_tab_feedback() -> None:
    backend = get_feedback_backend()
    records = [r for r in st.session_state.get("results", []) if not r.get("error")]

    st.subheader("Soumettre un feedback structuré")
    strategy_options = (
        [r["strategy_name"] for r in records]
        if records
        else [v["name"] for v in AVAILABLE_STRATEGIES.values()]
    )

    with st.form("feedback_form", clear_on_submit=True):
        chosen_name = st.selectbox("Stratégie évaluée", options=strategy_options)
        c1, c2, c3 = st.columns(3)
        faith_rating = c1.slider("Fidélité factuelle (1-5)", 1, 5, 4)
        conc_rating = c2.slider("Concision (1-5)", 1, 5, 4)
        flu_rating = c3.slider("Fluidité / Lisibilité (1-5)", 1, 5, 4)

        hallucination_flag = st.radio(
            "Hallucination observée ?",
            options=["Non", "Oui"],
            horizontal=True,
        )
        comment = st.text_area("Commentaire qualitatif (optionnel)", placeholder="Points forts, erreurs factuelles, omissions...")
        submitted = st.form_submit_button("💾 Enregistrer le feedback", type="primary")

        if submitted:
            matched = next((r for r in records if r["strategy_name"] == chosen_name), None)
            sid = matched["strategy_id"] if matched else next(
                (k for k, v in AVAILABLE_STRATEGIES.items() if v["name"] == chosen_name), "custom"
            )
            entry = FeedbackEntry(
                strategy_id=sid,
                strategy_name=chosen_name,
                faithfulness_rating=faith_rating,
                concision_rating=conc_rating,
                fluency_rating=flu_rating,
                hallucination_detected=(hallucination_flag == "Oui"),
                comment=comment.strip(),
                source_words=len(st.session_state.get("source_text", "").split()),
                summary_words=matched.get("summary_words", 0) if matched else 0,
                document_label=st.session_state.get("document_label", "custom"),
            )
            ok, msg = backend.save(entry)
            if ok:
                st.success(f"Feedback enregistré ! {msg}")
            else:
                st.warning(f"Feedback enregistré partiellement : {msg}")

    st.divider()
    st.subheader("Historique des feedbacks collectés")
    history = backend.load_all()
    if not history:
        st.info("Aucun feedback enregistré pour le moment.")
        return

    hist_df = pd.DataFrame(history)
    st.dataframe(hist_df, use_container_width=True, hide_index=True)

    if len(hist_df) > 0:
        agg = (
            hist_df.groupby("strategy_name", as_index=False)[
                ["faithfulness_rating", "concision_rating", "fluency_rating"]
            ]
            .mean()
            .round(2)
        )
        st.markdown("**Moyennes par stratégie**")
        st.dataframe(agg, use_container_width=True, hide_index=True)


def main() -> None:
    _init_session_state()
    samples = load_sample_texts()

    st.title("📝 Automated Multi-Document Text Summarization")
    st.caption(
        "Projet 2 (N° 18) — Comparaison multi-stratégies (Extractif, Hugging Face, LLM API, Map-Reduce), "
        "métriques automatiques (ROUGE, BLEU, BERTScore), audit anti-hallucination et feedback LLMOps."
    )

    cfg = _render_sidebar(samples)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🧪 Playground & Comparaison",
            "📊 Évaluation Automatique",
            "🛡️ Audit Hallucinations & Concision",
            "💬 Feedback Utilisateur",
        ]
    )

    with tab1:
        _render_tab_playground(cfg)
    with tab2:
        _render_tab_evaluation()
    with tab3:
        _render_tab_faithfulness()
    with tab4:
        _render_tab_feedback()


if __name__ == "__main__":
    main()
