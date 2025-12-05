"""Export module for TranscriptoSense results."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from src.core.config import ExportConfig
from src.core.models import PipelineResult


class Exporter:
    """Export pipeline results to various formats."""

    def __init__(
        self,
        config: Optional[ExportConfig] = None,
        output_dir: str = "./results",
    ):
        """
        Initialize exporter.

        Args:
            config: Export configuration
            output_dir: Output directory for exports
        """
        self.config = config or ExportConfig()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporter initialized, output dir: {self.output_dir}")

    def export(
        self,
        result: PipelineResult,
        formats: Optional[list[str]] = None,
        output_dir: Optional[str] = None,
    ) -> dict[str, Path]:
        """
        Export result to specified formats.

        Args:
            result: Pipeline result to export
            formats: List of formats (json, docx, pdf, csv, ics)
            output_dir: Override output directory

        Returns:
            Dictionary mapping format to output file path
        """
        formats = formats or self.config.formats
        output_dir = Path(output_dir) if output_dir else self.output_dir

        exported_files = {}

        for fmt in formats:
            fmt_lower = fmt.lower()
            try:
                if fmt_lower == "json":
                    path = self._export_json(result, output_dir)
                elif fmt_lower == "docx":
                    path = self._export_docx(result, output_dir)
                elif fmt_lower == "pdf":
                    path = self._export_pdf(result, output_dir)
                elif fmt_lower == "csv":
                    path = self._export_csv(result, output_dir)
                elif fmt_lower == "ics":
                    path = self._export_ics(result, output_dir)
                else:
                    logger.warning(f"Unknown export format: {fmt}")
                    continue

                exported_files[fmt_lower] = path
                logger.info(f"Exported to {fmt_lower}: {path}")

            except Exception as e:
                logger.error(f"Failed to export {fmt}: {e}")

        return exported_files

    def _export_json(self, result: PipelineResult, output_dir: Path) -> Path:
        """Export result to JSON."""
        path = output_dir / f"{result.job_id}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                result.model_dump(),
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        return path

    def _export_docx(self, result: PipelineResult, output_dir: Path) -> Path:
        """Export result to DOCX."""
        from docx import Document
        from docx.shared import Inches, Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        doc = Document()

        # Title
        title = doc.add_heading("TranscriptoSense - Rapport", level=0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Metadata
        doc.add_paragraph(f"Job ID: {result.job_id}")
        doc.add_paragraph(f"Fichier: {result.audio_file}")
        doc.add_paragraph(f"Date: {result.created_at.strftime('%d/%m/%Y %H:%M')}")
        doc.add_paragraph(f"Niveau: {result.complexity_level}")
        doc.add_paragraph()

        # Transcription
        if result.transcription:
            doc.add_heading("Transcription", level=1)

            # Duration and speakers
            doc.add_paragraph(
                f"Durée: {result.transcription.audio_duration:.1f}s | "
                f"Locuteurs: {len(result.transcription.speakers)} | "
                f"Langues: {', '.join(str(l) for l in result.transcription.detected_languages)}"
            )

            # Full text
            doc.add_heading("Texte complet", level=2)
            doc.add_paragraph(result.transcription.full_text)

            # Segments
            doc.add_heading("Segments", level=2)
            for seg in result.transcription.segments[:100]:  # Limit
                speaker = seg.speaker_id or "Unknown"
                timestamp = f"[{self._format_time(seg.start)} - {self._format_time(seg.end)}]"
                doc.add_paragraph(f"{speaker} {timestamp}: {seg.text}")

        # Semantic analysis
        if result.semantic:
            doc.add_page_break()
            doc.add_heading("Analyse Sémantique", level=1)

            # Summaries
            if result.semantic.summaries:
                doc.add_heading("Résumés", level=2)
                for summary in result.semantic.summaries:
                    method = summary.method
                    doc.add_paragraph(f"[{method}] {summary.text}")

            # Entities
            if result.semantic.entities:
                doc.add_heading("Entités Nommées", level=2)
                entities_by_type: dict[str, list[str]] = {}
                for entity in result.semantic.entities:
                    t = str(entity.type)
                    if t not in entities_by_type:
                        entities_by_type[t] = []
                    entities_by_type[t].append(entity.text)

                for entity_type, texts in entities_by_type.items():
                    doc.add_paragraph(f"{entity_type}: {', '.join(set(texts))}")

            # Keywords
            if result.semantic.keywords:
                doc.add_heading("Mots-clés", level=2)
                keywords_text = ", ".join(kw.text for kw in result.semantic.keywords[:20])
                doc.add_paragraph(keywords_text)

            # Action items
            if result.semantic.action_items:
                doc.add_heading("Actions à Faire", level=2)
                for action in result.semantic.action_items:
                    priority = action.priority
                    doc.add_paragraph(f"[{priority}] {action.text}")

            # Decisions
            if result.semantic.decisions:
                doc.add_heading("Décisions", level=2)
                for decision in result.semantic.decisions:
                    doc.add_paragraph(f"• {decision.text}")

        # Save
        path = output_dir / f"{result.job_id}.docx"
        doc.save(str(path))

        return path

    def _export_pdf(self, result: PipelineResult, output_dir: Path) -> Path:
        """Export result to PDF."""
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

        path = output_dir / f"{result.job_id}.pdf"
        doc = SimpleDocTemplate(str(path), pagesize=A4)

        styles = getSampleStyleSheet()
        title_style = styles["Title"]
        heading_style = styles["Heading1"]
        heading2_style = styles["Heading2"]
        normal_style = styles["Normal"]

        # Add custom Arabic-friendly style
        arabic_style = ParagraphStyle(
            "Arabic",
            parent=normal_style,
            fontName="Helvetica",
            fontSize=10,
            leading=14,
        )

        elements = []

        # Title
        elements.append(Paragraph("TranscriptoSense - Rapport", title_style))
        elements.append(Spacer(1, 0.25 * inch))

        # Metadata
        elements.append(Paragraph(f"Job ID: {result.job_id}", normal_style))
        elements.append(Paragraph(f"Fichier: {result.audio_file}", normal_style))
        elements.append(
            Paragraph(f"Date: {result.created_at.strftime('%d/%m/%Y %H:%M')}", normal_style)
        )
        elements.append(Paragraph(f"Niveau: {result.complexity_level}", normal_style))
        elements.append(Spacer(1, 0.5 * inch))

        # Transcription
        if result.transcription:
            elements.append(Paragraph("Transcription", heading_style))
            elements.append(
                Paragraph(
                    f"Durée: {result.transcription.audio_duration:.1f}s | "
                    f"Locuteurs: {len(result.transcription.speakers)}",
                    normal_style,
                )
            )
            elements.append(Spacer(1, 0.25 * inch))

            elements.append(Paragraph("Texte complet", heading2_style))
            # Escape special characters for ReportLab
            full_text = result.transcription.full_text.replace("&", "&amp;")
            full_text = full_text.replace("<", "&lt;").replace(">", "&gt;")
            elements.append(Paragraph(full_text[:5000], arabic_style))  # Limit length
            elements.append(Spacer(1, 0.25 * inch))

        # Semantic
        if result.semantic:
            elements.append(PageBreak())
            elements.append(Paragraph("Analyse Sémantique", heading_style))

            if result.semantic.summaries:
                elements.append(Paragraph("Résumés", heading2_style))
                for summary in result.semantic.summaries:
                    summary_text = summary.text.replace("&", "&amp;")
                    summary_text = summary_text.replace("<", "&lt;").replace(">", "&gt;")
                    elements.append(Paragraph(f"[{summary.method}] {summary_text}", normal_style))
                elements.append(Spacer(1, 0.25 * inch))

            if result.semantic.action_items:
                elements.append(Paragraph("Actions à Faire", heading2_style))
                for action in result.semantic.action_items:
                    action_text = action.text.replace("&", "&amp;")
                    action_text = action_text.replace("<", "&lt;").replace(">", "&gt;")
                    elements.append(
                        Paragraph(f"• [{action.priority}] {action_text}", normal_style)
                    )

        doc.build(elements)
        return path

    def _export_csv(self, result: PipelineResult, output_dir: Path) -> Path:
        """Export action items and decisions to CSV."""
        import csv

        path = output_dir / f"{result.job_id}.csv"

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # Header
            writer.writerow([
                "Type", "Text", "Priority", "Assignee", "Due Date",
                "Decision Maker", "Timestamp", "Confidence"
            ])

            # Action items
            if result.semantic:
                for action in result.semantic.action_items:
                    writer.writerow([
                        "Action",
                        action.text,
                        action.priority,
                        action.assignee or "",
                        action.due_date.isoformat() if action.due_date else "",
                        "",
                        action.timestamp or "",
                        action.confidence,
                    ])

                # Decisions
                for decision in result.semantic.decisions:
                    writer.writerow([
                        "Decision",
                        decision.text,
                        "",
                        "",
                        "",
                        decision.decision_maker or "",
                        decision.timestamp or "",
                        decision.confidence,
                    ])

        return path

    def _export_ics(self, result: PipelineResult, output_dir: Path) -> Path:
        """Export action items to ICS calendar."""
        from icalendar import Calendar, Todo
        from datetime import timedelta

        cal = Calendar()
        cal.add("prodid", "-//TranscriptoSense//EN")
        cal.add("version", "2.0")

        if result.semantic:
            for action in result.semantic.action_items:
                todo = Todo()
                todo.add("summary", action.text[:100])
                todo.add("description", action.text)

                if action.due_date:
                    todo.add("due", action.due_date)
                else:
                    # Default to 1 week from now
                    todo.add("due", datetime.now() + timedelta(days=7))

                # Priority mapping
                priority_map = {"high": 1, "medium": 5, "low": 9}
                todo.add("priority", priority_map.get(action.priority, 5))

                if action.assignee:
                    todo.add("attendee", f"mailto:{action.assignee}@example.com")

                cal.add_component(todo)

        path = output_dir / f"{result.job_id}.ics"
        with open(path, "wb") as f:
            f.write(cal.to_ical())

        return path

    def _format_time(self, seconds: float) -> str:
        """Format seconds as MM:SS."""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
