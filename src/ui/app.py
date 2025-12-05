"""Streamlit UI for TranscriptoSense."""
from __future__ import annotations

import io
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import streamlit as st
import httpx

# Configuration
API_BASE_URL = "http://localhost:8000"

# Page config
st.set_page_config(
    page_title="TranscriptoSense",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    /* Main headers */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #888;
        margin-bottom: 2rem;
    }
    
    /* Cards and containers - dark theme compatible */
    .metric-card {
        background-color: rgba(128, 128, 128, 0.1);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    
    /* Segment boxes */
    .segment-box {
        background-color: rgba(31, 119, 180, 0.1);
        padding: 1rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
        border-radius: 0 0.5rem 0.5rem 0;
        color: inherit;
    }
    .segment-box p {
        color: inherit;
        margin-top: 0.5rem;
    }
    
    /* Speaker tags */
    .speaker-tag {
        background-color: #1f77b4;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-size: 0.8rem;
    }
    
    /* Timestamps */
    .timestamp {
        color: #888;
        font-size: 0.8rem;
    }
    
    /* Entity tags - dark theme compatible */
    .entity-tag {
        display: inline-block;
        padding: 0.3rem 0.6rem;
        margin: 0.2rem;
        border-radius: 0.3rem;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .entity-person { 
        background-color: rgba(21, 101, 192, 0.2); 
        color: #64b5f6;
        border: 1px solid #64b5f6;
    }
    .entity-org { 
        background-color: rgba(194, 24, 91, 0.2); 
        color: #f48fb1;
        border: 1px solid #f48fb1;
    }
    .entity-loc { 
        background-color: rgba(46, 125, 50, 0.2); 
        color: #81c784;
        border: 1px solid #81c784;
    }
    .entity-per { 
        background-color: rgba(21, 101, 192, 0.2); 
        color: #64b5f6;
        border: 1px solid #64b5f6;
    }
    .entity-misc { 
        background-color: rgba(255, 152, 0, 0.2); 
        color: #ffb74d;
        border: 1px solid #ffb74d;
    }
    .entity-date { 
        background-color: rgba(156, 39, 176, 0.2); 
        color: #ce93d8;
        border: 1px solid #ce93d8;
    }
    
    /* Keywords - dark theme compatible */
    .keyword-tag {
        display: inline-block;
        margin: 0.3rem;
        padding: 0.4rem 0.8rem;
        border-radius: 0.4rem;
        background-color: rgba(33, 150, 243, 0.15);
        color: #64b5f6;
        border: 1px solid rgba(33, 150, 243, 0.4);
        font-weight: 500;
    }
    
    /* Action items - dark theme compatible */
    .action-item {
        background-color: rgba(128, 128, 128, 0.1);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #ff9800;
        color: inherit;
    }
    .action-item p {
        color: inherit;
        margin: 0.3rem 0;
    }
    .action-item .meta {
        color: #888;
        font-size: 0.8rem;
    }
    
    /* Decision boxes - dark theme compatible */
    .decision-box {
        background-color: rgba(76, 175, 80, 0.1);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #4caf50;
        color: inherit;
    }
    .decision-box p {
        color: inherit;
        margin: 0.3rem 0;
    }
    .decision-box .meta {
        color: #888;
        font-size: 0.8rem;
    }
    
    /* Summary boxes */
    .summary-box {
        background-color: rgba(103, 58, 183, 0.1);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #673ab7;
        color: inherit;
    }
</style>
""", unsafe_allow_html=True)


def main() -> None:
    """Main Streamlit application."""
    # Header
    st.markdown('<p class="main-header">🎙️ TranscriptoSense</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Transcription et analyse sémantique multilingue (FR/AR/Darija)</p>',
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        complexity_level = st.selectbox(
            "Niveau de complexité",
            options=["bronze", "silver", "gold", "platinum"],
            index=1,
            help="Bronze: basique, Silver: amélioré, Gold: avancé, Platinum: complet",
        )

        st.markdown("---")

        st.markdown("### 📊 Niveaux")
        levels_info = {
            "bronze": "ASR basique + extraction par règles",
            "silver": "Diarisation + NER + mots-clés",
            "gold": "SRL/SVO + classification fine",
            "platinum": "Streaming + apprentissage continu",
        }
        for level, desc in levels_info.items():
            icon = "✅" if level == complexity_level else "⬜"
            st.markdown(f"{icon} **{level.title()}**: {desc}")

        st.markdown("---")

        st.markdown("### 🔗 Liens")
        st.markdown("- [API Docs](http://localhost:8000/docs)")
        st.markdown("- [GitHub](https://github.com/your-repo)")

    # Main content
    tabs = st.tabs(["📤 Upload", "📝 Résultats", "🔍 Analyse", "📥 Export"])

    with tabs[0]:
        render_upload_tab(complexity_level)

    with tabs[1]:
        render_results_tab()

    with tabs[2]:
        render_analysis_tab()

    with tabs[3]:
        render_export_tab()


def render_upload_tab(complexity_level: str) -> None:
    """Render the upload tab."""
    st.header("📤 Upload Audio")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Sélectionner un fichier audio",
            type=["wav", "mp3", "m4a", "flac", "ogg", "webm"],
            help="Formats supportés: WAV, MP3, M4A, FLAC, OGG, WebM",
        )

        if uploaded_file:
            st.audio(uploaded_file)

            # Options
            with st.expander("🔧 Options avancées"):
                language = st.selectbox(
                    "Langue (optionnel)",
                    options=[None, "fr", "ar"],
                    format_func=lambda x: "Auto-détection" if x is None else {"fr": "Français", "ar": "Arabe"}[x],
                )

                query = st.text_input(
                    "Question pour résumé ciblé (optionnel)",
                    placeholder="Ex: Quelles sont les décisions prises?",
                )

                run_semantic = st.checkbox("Exécuter l'analyse sémantique", value=True)

            # Process button
            if st.button("🚀 Lancer le traitement", type="primary"):
                process_audio(uploaded_file, complexity_level, language, query, run_semantic)

    with col2:
        st.markdown("### 📋 Instructions")
        st.markdown("""
        1. Sélectionnez un fichier audio
        2. Choisissez le niveau de complexité
        3. Cliquez sur "Lancer le traitement"
        4. Consultez les résultats dans l'onglet "Résultats"
        """)

        st.markdown("### 🎯 Langues supportées")
        st.markdown("""
        - 🇫🇷 Français
        - 🇸🇦 Arabe
        - 🇲🇦 Darija (dialecte marocain)
        """)


def process_audio(
    uploaded_file: Any,
    complexity_level: str,
    language: Optional[str],
    query: Optional[str],
    run_semantic: bool,
) -> None:
    """Process uploaded audio file."""
    with st.spinner("Traitement en cours..."):
        try:
            # Prepare request
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            params = {
                "complexity_level": complexity_level,
                "run_semantic": run_semantic,
            }
            if language:
                params["language"] = language
            if query:
                params["query"] = query

            # Send to API
            with httpx.Client(timeout=300.0) as client:
                response = client.post(
                    f"{API_BASE_URL}/api/v1/pipeline",
                    files=files,
                    params=params,
                )

                if response.status_code == 200:
                    result = response.json()
                    job_id = result["job_id"]
                    st.session_state["current_job_id"] = job_id
                    st.success(f"Traitement démarré! Job ID: {job_id}")

                    # Poll for completion
                    poll_job_status(job_id)
                else:
                    st.error(f"Erreur: {response.text}")

        except httpx.ConnectError:
            st.error("❌ Impossible de se connecter à l'API. Vérifiez que le serveur est démarré.")
            st.info("Lancez le serveur avec: `uvicorn src.api.main:app --reload`")
        except Exception as e:
            st.error(f"Erreur: {str(e)}")


def poll_job_status(job_id: str) -> None:
    """Poll job status until completion."""
    progress_bar = st.progress(0)
    status_text = st.empty()

    max_attempts = 120  # 10 minutes max
    attempt = 0

    while attempt < max_attempts:
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(f"{API_BASE_URL}/api/v1/status/{job_id}")

                if response.status_code == 200:
                    status = response.json()

                    if status["status"] == "completed":
                        progress_bar.progress(100)
                        status_text.success(
                            f"✅ Traitement terminé en {status['processing_time']:.1f}s"
                        )
                        fetch_and_store_result(job_id)
                        return

                    elif status["status"] == "failed":
                        progress_bar.progress(100)
                        status_text.error(f"❌ Échec: {status.get('errors', ['Unknown error'])}")
                        return

                    else:
                        progress = min(attempt / max_attempts * 100, 95)
                        progress_bar.progress(int(progress))
                        status_text.info(f"⏳ Status: {status['status']}...")

        except Exception as e:
            status_text.warning(f"Erreur de connexion: {e}")

        time.sleep(5)
        attempt += 1

    status_text.error("⏰ Timeout: le traitement prend trop de temps")


def fetch_and_store_result(job_id: str) -> None:
    """Fetch and store job result."""
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.get(f"{API_BASE_URL}/api/v1/result/{job_id}")

            if response.status_code == 200:
                st.session_state["current_result"] = response.json()
                st.rerun()

    except Exception as e:
        st.error(f"Erreur lors de la récupération: {e}")


def render_results_tab() -> None:
    """Render the results tab."""
    st.header("📝 Résultats de transcription")

    if "current_result" not in st.session_state:
        st.info("Aucun résultat disponible. Uploadez un fichier audio d'abord.")
        return

    result = st.session_state["current_result"]

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    transcription = result.get("transcription", {})

    with col1:
        duration = transcription.get("audio_duration", 0)
        st.metric("⏱️ Durée", f"{duration:.1f}s")

    with col2:
        speakers = len(transcription.get("speakers", []))
        st.metric("👥 Locuteurs", speakers)

    with col3:
        segments = len(transcription.get("segments", []))
        st.metric("📊 Segments", segments)

    with col4:
        languages = transcription.get("detected_languages", [])
        st.metric("🌍 Langues", ", ".join(languages) if languages else "N/A")

    st.markdown("---")

    # Full text
    st.subheader("📄 Transcription complète")
    full_text = transcription.get("full_text", "")
    st.text_area("", full_text, height=200, label_visibility="collapsed")

    # Segments with timestamps
    st.subheader("📋 Segments avec timestamps")

    segments = transcription.get("segments", [])
    for seg in segments[:50]:  # Limit to first 50
        speaker = seg.get("speaker_id", "Unknown")
        start = seg.get("start", 0)
        end = seg.get("end", 0)
        text = seg.get("text", "")

        st.markdown(f"""
        <div class="segment-box">
            <span class="speaker-tag">{speaker}</span>
            <span class="timestamp">[{format_timestamp(start)} - {format_timestamp(end)}]</span>
            <p style="margin-top: 0.5rem;">{text}</p>
        </div>
        """, unsafe_allow_html=True)


def render_analysis_tab() -> None:
    """Render the semantic analysis tab."""
    st.header("🔍 Analyse sémantique")

    if "current_result" not in st.session_state:
        st.info("Aucun résultat disponible.")
        return

    result = st.session_state["current_result"]
    semantic = result.get("semantic", {})

    if not semantic:
        st.warning("L'analyse sémantique n'a pas été exécutée pour ce job.")
        return

    # Tabs for different analyses
    analysis_tabs = st.tabs([
        "📚 Résumé",
        "🏷️ Entités",
        "🔑 Mots-clés",
        "📊 Topics",
        "😊 Sentiment",
        "✅ Actions",
        "📌 Décisions",
    ])

    with analysis_tabs[0]:
        render_summaries(semantic.get("summaries", []))

    with analysis_tabs[1]:
        render_entities(semantic.get("entities", []))

    with analysis_tabs[2]:
        render_keywords(semantic.get("keywords", []))

    with analysis_tabs[3]:
        render_topics(semantic.get("topics", []))

    with analysis_tabs[4]:
        render_sentiment(semantic)

    with analysis_tabs[5]:
        render_action_items(semantic.get("action_items", []))

    with analysis_tabs[6]:
        render_decisions(semantic.get("decisions", []))


def render_summaries(summaries: list) -> None:
    """Render summaries section."""
    st.subheader("📚 Résumés")

    if not summaries:
        st.info("Aucun résumé disponible.")
        return

    for i, summary in enumerate(summaries):
        method = summary.get("method", "unknown")
        query = summary.get("query")
        text = summary.get("text", "")

        title = f"📝 Résumé ({method})"
        if query:
            title += f" - Question: {query}"

        with st.expander(title, expanded=(i == 0)):
            st.markdown(f"""
            <div class="summary-box">
                {text}
            </div>
            """, unsafe_allow_html=True)


def render_entities(entities: list) -> None:
    """Render entities section."""
    st.subheader("🏷️ Entités nommées")

    if not entities:
        st.info("Aucune entité détectée.")
        return

    # Group by type
    by_type: dict[str, list] = {}
    for entity in entities:
        entity_type = entity.get("type", "MISC")
        if entity_type not in by_type:
            by_type[entity_type] = []
        by_type[entity_type].append(entity.get("text"))

    # Type labels for better display
    type_labels = {
        "PER": "👤 Personnes",
        "PERSON": "👤 Personnes",
        "ORG": "🏢 Organisations",
        "LOC": "📍 Lieux",
        "GPE": "📍 Lieux",
        "DATE": "📅 Dates",
        "MISC": "🏷️ Divers",
    }

    # Display each type
    for entity_type, texts in by_type.items():
        label = type_labels.get(entity_type, f"🏷️ {entity_type}")
        st.markdown(f"**{label}**")
        
        # Create tags HTML
        css_class = f"entity-{entity_type.lower()}"
        tags_html = '<div style="line-height: 2.2; margin-bottom: 1rem;">'
        for text in set(texts):
            tags_html += f'<span class="entity-tag {css_class}">{text}</span>'
        tags_html += '</div>'
        
        st.markdown(tags_html, unsafe_allow_html=True)


def render_keywords(keywords: list) -> None:
    """Render keywords section."""
    st.subheader("🔑 Mots-clés")

    if not keywords:
        st.info("Aucun mot-clé extrait.")
        return

    # Create word cloud-like display with dark theme compatible colors
    keyword_html = '<div style="line-height: 2.5;">'
    for kw in keywords[:20]:
        text = kw.get("text", "")
        score = kw.get("score", 0)
        # Scale font size by score (between 0.9 and 1.5 rem)
        size = 0.9 + score * 0.6

        keyword_html += f'<span class="keyword-tag" style="font-size: {size}rem;">{text}</span>'
    
    keyword_html += '</div>'
    st.markdown(keyword_html, unsafe_allow_html=True)
    
    # Also show as a table for clarity
    if len(keywords) > 0:
        st.markdown("---")
        st.markdown("**Détails des mots-clés:**")
        for kw in keywords[:10]:
            text = kw.get("text", "")
            score = kw.get("score", 0)
            st.progress(score, text=f"{text} ({score:.0%})")


def render_topics(topics: list) -> None:
    """Render topics section."""
    st.subheader("📊 Topics détectés")

    if not topics:
        st.info("Aucun topic détecté. Cela peut arriver avec des textes courts.")
        return

    for topic in topics:
        label = topic.get("label", "Unknown")
        keywords = topic.get("keywords", [])
        confidence = topic.get("confidence", 0)

        with st.expander(f"📌 {label}", expanded=True):
            st.progress(confidence, text=f"Confiance: {confidence:.0%}")
            if keywords:
                keywords_html = '<div style="margin-top: 0.5rem;">'
                for kw in keywords[:5]:
                    keywords_html += f'<span class="keyword-tag" style="font-size: 0.85rem;">{kw}</span>'
                keywords_html += '</div>'
                st.markdown(keywords_html, unsafe_allow_html=True)


def render_sentiment(semantic: dict) -> None:
    """Render sentiment section."""
    st.subheader("😊 Analyse de sentiment")

    overall = semantic.get("overall_sentiment")

    if overall:
        label = overall.get("label", "neutral")
        score = overall.get("score", 0)

        emoji_map = {
            "positive": "😊",
            "negative": "😞",
            "neutral": "😐",
        }
        color_map = {
            "positive": "#4caf50",
            "negative": "#f44336",
            "neutral": "#ff9800",
        }
        emoji = emoji_map.get(label, "😐")
        color = color_map.get(label, "#ff9800")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; background-color: rgba(128,128,128,0.1); border-radius: 0.5rem; border-left: 4px solid {color};">
                <p style="font-size: 2rem; margin: 0;">{emoji}</p>
                <p style="font-size: 1.2rem; font-weight: bold; margin: 0.5rem 0;">{label.title()}</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.metric("Confiance", f"{score:.0%}")
    else:
        st.info("Analyse de sentiment non disponible.")
        return

    # Segment sentiments
    sentiments = semantic.get("sentiments", [])
    if sentiments:
        st.markdown("---")
        st.markdown("**Distribution par segment:**")
        positive = sum(1 for s in sentiments if s.get("label") == "positive")
        negative = sum(1 for s in sentiments if s.get("label") == "negative")
        neutral = sum(1 for s in sentiments if s.get("label") == "neutral")

        total = max(len(sentiments), 1)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("😊 Positif", f"{positive} ({positive/total:.0%})")
        with col2:
            st.metric("😐 Neutre", f"{neutral} ({neutral/total:.0%})")
        with col3:
            st.metric("😞 Négatif", f"{negative} ({negative/total:.0%})")


def render_action_items(action_items: list) -> None:
    """Render action items section."""
    st.subheader("✅ Actions à faire")

    if not action_items:
        st.info("Aucune action détectée.")
        return

    for action in action_items:
        priority = action.get("priority", "medium")
        text = action.get("text", "")
        assignee = action.get("assignee")
        due_date = action.get("due_date")
        timestamp = action.get("timestamp")

        priority_colors = {
            "high": "🔴",
            "medium": "🟡",
            "low": "🟢",
        }
        priority_icon = priority_colors.get(priority, "⚪")

        info_parts = []
        if assignee:
            info_parts.append(f"👤 {assignee}")
        if due_date:
            info_parts.append(f"📅 {due_date}")
        if timestamp:
            info_parts.append(f"⏱️ {format_timestamp(timestamp)}")

        info_str = " | ".join(info_parts) if info_parts else ""

        st.markdown(f"""
        <div class="action-item">
            <p>{priority_icon} <strong>{text}</strong></p>
            <p class="meta">{info_str}</p>
        </div>
        """, unsafe_allow_html=True)


def render_decisions(decisions: list) -> None:
    """Render decisions section."""
    st.subheader("📌 Décisions")

    if not decisions:
        st.info("Aucune décision détectée.")
        return

    for decision in decisions:
        text = decision.get("text", "")
        decision_maker = decision.get("decision_maker")
        timestamp = decision.get("timestamp")

        info_parts = []
        if decision_maker:
            info_parts.append(f"👤 {decision_maker}")
        if timestamp:
            info_parts.append(f"⏱️ {format_timestamp(timestamp)}")

        info_str = " | ".join(info_parts) if info_parts else ""

        st.markdown(f"""
        <div class="decision-box">
            <p>📌 <strong>{text}</strong></p>
            <p class="meta">{info_str}</p>
        </div>
        """, unsafe_allow_html=True)


def render_export_tab() -> None:
    """Render the export tab."""
    st.header("📥 Export")

    if "current_result" not in st.session_state:
        st.info("Aucun résultat à exporter.")
        return

    result = st.session_state["current_result"]
    job_id = result.get("job_id", "unknown")

    st.markdown("### Formats disponibles")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("📄 JSON", use_container_width=True):
            download_json(result)

    with col2:
        if st.button("📝 DOCX", use_container_width=True):
            export_format(job_id, "docx")

    with col3:
        if st.button("📑 PDF", use_container_width=True):
            export_format(job_id, "pdf")

    with col4:
        if st.button("📊 CSV", use_container_width=True):
            export_format(job_id, "csv")

    st.markdown("---")

    # Quick JSON preview
    st.subheader("📋 Aperçu JSON")
    st.json(result, expanded=False)


def download_json(result: dict) -> None:
    """Download result as JSON."""
    json_str = json.dumps(result, indent=2, ensure_ascii=False, default=str)
    st.download_button(
        label="💾 Télécharger JSON",
        data=json_str,
        file_name=f"transcriptosense_{result.get('job_id', 'result')}.json",
        mime="application/json",
    )


def export_format(job_id: str, format: str) -> None:
    """Export to specific format via API and provide download."""
    try:
        with httpx.Client(timeout=60.0) as client:
            # First, trigger the export creation
            response = client.post(
                f"{API_BASE_URL}/api/v1/export/{job_id}",
                params={"formats": [format]},
            )

            if response.status_code == 200:
                result = response.json()
                download_url = result.get("files", {}).get(format)
                
                if download_url:
                    # Download the file from API
                    file_response = client.get(f"{API_BASE_URL}{download_url}")
                    
                    if file_response.status_code == 200:
                        # Determine file extension and mime type
                        ext_map = {
                            "docx": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
                            "pdf": ("pdf", "application/pdf"),
                            "csv": ("csv", "text/csv"),
                            "ics": ("ics", "text/calendar"),
                        }
                        ext, mime = ext_map.get(format, (format, "application/octet-stream"))
                        
                        # Provide download button
                        st.download_button(
                            label=f"💾 Télécharger {format.upper()}",
                            data=file_response.content,
                            file_name=f"transcriptosense_{job_id}.{ext}",
                            mime=mime,
                        )
                    else:
                        st.error(f"Erreur téléchargement: {file_response.status_code}")
                else:
                    st.error("URL de téléchargement non trouvée")
            else:
                st.error(f"Erreur export: {response.text}")

    except httpx.ConnectError:
        st.error("Impossible de se connecter à l'API.")
    except Exception as e:
        st.error(f"Erreur: {e}")


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


if __name__ == "__main__":
    main()
