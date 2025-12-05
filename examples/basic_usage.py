"""
Example: Basic Pipeline Usage

This script demonstrates how to use the TranscriptoSense pipeline
for audio transcription and semantic analysis.
"""
from pathlib import Path
import json

from src.core.pipeline import TranscriptoPipeline


def main():
    # Initialize pipeline with Silver complexity level
    print("Initializing TranscriptoSense pipeline...")
    pipeline = TranscriptoPipeline(complexity_level="silver")
    
    # Path to your audio file
    # Replace with your actual audio file path
    audio_file = Path("examples/sample_audio.wav")
    
    if not audio_file.exists():
        print(f"Audio file not found: {audio_file}")
        print("Please provide an audio file to test the pipeline.")
        print("\nCreating a mock result for demonstration...")
        
        # Create mock result for demonstration
        from src.core.models import (
            PipelineResult,
            TranscriptionResult,
            SemanticResult,
            Segment,
            Speaker,
            Language,
            Keyword,
            Entity,
            EntityType,
            ActionItem,
            ActionPriority,
            Decision,
            Summary,
            Sentiment,
            SentimentLabel,
        )
        
        # Mock transcription
        transcription = TranscriptionResult(
            audio_duration=120.0,
            speakers=[
                Speaker(id="SPEAKER_00", label="Speaker 1", total_speaking_time=80.0, segment_count=5),
                Speaker(id="SPEAKER_01", label="Speaker 2", total_speaking_time=40.0, segment_count=3),
            ],
            segments=[
                Segment(
                    id="seg_001",
                    speaker_id="SPEAKER_00",
                    start=0.0,
                    end=15.0,
                    text="Bonjour à tous, nous allons discuter du projet aujourd'hui.",
                    language=Language.FRENCH,
                    confidence=0.95,
                ),
                Segment(
                    id="seg_002",
                    speaker_id="SPEAKER_01",
                    start=15.0,
                    end=30.0,
                    text="Merci. Il faut envoyer le rapport avant vendredi.",
                    language=Language.FRENCH,
                    confidence=0.92,
                ),
                Segment(
                    id="seg_003",
                    speaker_id="SPEAKER_00",
                    start=30.0,
                    end=45.0,
                    text="Nous avons décidé d'utiliser Python pour le développement.",
                    language=Language.FRENCH,
                    confidence=0.94,
                ),
            ],
            full_text="Bonjour à tous, nous allons discuter du projet aujourd'hui. Merci. Il faut envoyer le rapport avant vendredi. Nous avons décidé d'utiliser Python pour le développement.",
            detected_languages=[Language.FRENCH],
            has_code_switching=False,
        )
        
        # Mock semantic analysis
        semantic = SemanticResult(
            entities=[
                Entity(text="Python", type=EntityType.MISC, start_char=100, end_char=106, confidence=0.9),
            ],
            keywords=[
                Keyword(text="projet", score=0.85, frequency=2),
                Keyword(text="rapport", score=0.75, frequency=1),
                Keyword(text="développement", score=0.70, frequency=1),
            ],
            action_items=[
                ActionItem(
                    id="act_001",
                    text="envoyer le rapport avant vendredi",
                    priority=ActionPriority.HIGH,
                    segment_id="seg_002",
                    timestamp=15.0,
                    confidence=0.85,
                ),
            ],
            decisions=[
                Decision(
                    id="dec_001",
                    text="utiliser Python pour le développement",
                    segment_id="seg_003",
                    timestamp=30.0,
                    confidence=0.80,
                ),
            ],
            summaries=[
                Summary(
                    text="Réunion de projet où il a été décidé d'utiliser Python. Action: envoyer le rapport avant vendredi.",
                    method="extractive",
                    source_segments=["seg_001", "seg_002", "seg_003"],
                ),
            ],
            overall_sentiment=Sentiment(label=SentimentLabel.NEUTRAL, score=0.6),
        )
        
        result = PipelineResult(
            job_id="demo-001",
            status="completed",
            audio_file="sample_audio.wav",
            complexity_level="silver",
            transcription=transcription,
            semantic=semantic,
            processing_time=5.0,
        )
    else:
        # Run actual pipeline
        print(f"Processing audio file: {audio_file}")
        result = pipeline.process(
            audio_path=audio_file,
            run_transcription=True,
            run_semantic=True,
        )
    
    # Display results
    print("\n" + "=" * 60)
    print("TRANSCRIPTOSENSE RESULTS")
    print("=" * 60)
    
    print(f"\n📋 Job ID: {result.job_id}")
    print(f"📊 Status: {result.status}")
    print(f"⏱️  Processing time: {result.processing_time:.2f}s")
    
    if result.transcription:
        t = result.transcription
        print(f"\n📝 TRANSCRIPTION:")
        print(f"   Duration: {t.audio_duration:.1f}s")
        print(f"   Speakers: {len(t.speakers)}")
        print(f"   Segments: {len(t.segments)}")
        print(f"   Languages: {[str(l) for l in t.detected_languages]}")
        print(f"\n   Full text:\n   {t.full_text[:500]}...")
    
    if result.semantic:
        s = result.semantic
        print(f"\n🔍 SEMANTIC ANALYSIS:")
        
        if s.keywords:
            print(f"\n   Keywords:")
            for kw in s.keywords[:5]:
                print(f"      - {kw.text} (score: {kw.score:.2f})")
        
        if s.entities:
            print(f"\n   Entities:")
            for ent in s.entities[:5]:
                print(f"      - {ent.text} ({ent.type})")
        
        if s.action_items:
            print(f"\n   Action Items:")
            for action in s.action_items:
                print(f"      - [{action.priority}] {action.text}")
        
        if s.decisions:
            print(f"\n   Decisions:")
            for dec in s.decisions:
                print(f"      - {dec.text}")
        
        if s.summaries:
            print(f"\n   Summary:")
            for summary in s.summaries:
                print(f"      [{summary.method}] {summary.text[:200]}...")
        
        if s.overall_sentiment:
            print(f"\n   Overall Sentiment: {s.overall_sentiment.label} ({s.overall_sentiment.score:.2f})")
    
    # Export results
    print("\n" + "=" * 60)
    print("EXPORTING RESULTS")
    print("=" * 60)
    
    from src.export.exporter import Exporter
    
    exporter = Exporter(output_dir="./results")
    export_paths = exporter.export(result, formats=["json", "docx"])
    
    for fmt, path in export_paths.items():
        print(f"   Exported {fmt}: {path}")
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()
