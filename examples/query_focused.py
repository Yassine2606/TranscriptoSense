"""
Example: Query-Focused Summarization

This script demonstrates how to use query-focused summarization
to get specific information from a transcription.
"""
from src.core.pipeline import TranscriptoPipeline
from src.core.models import (
    TranscriptionResult,
    SemanticResult,
    Segment,
    Language,
)


def main():
    # Create a sample transcription (in production, this would come from actual audio)
    transcription = TranscriptionResult(
        audio_duration=300.0,
        segments=[
            Segment(
                id="seg_001",
                start=0.0,
                end=30.0,
                text="Bienvenue à la réunion mensuelle. Nous allons discuter des progrès du projet Alpha.",
                language=Language.FRENCH,
            ),
            Segment(
                id="seg_002",
                start=30.0,
                end=60.0,
                text="Le budget alloué pour ce trimestre est de 50 000 euros. Nous avons dépensé 35 000 euros jusqu'à présent.",
                language=Language.FRENCH,
            ),
            Segment(
                id="seg_003",
                start=60.0,
                end=90.0,
                text="L'équipe de développement a terminé la phase 1. La phase 2 commencera la semaine prochaine.",
                language=Language.FRENCH,
            ),
            Segment(
                id="seg_004",
                start=90.0,
                end=120.0,
                text="Il y a eu quelques problèmes techniques avec le serveur, mais ils ont été résolus.",
                language=Language.FRENCH,
            ),
            Segment(
                id="seg_005",
                start=120.0,
                end=150.0,
                text="Pour les prochaines étapes, il faut embaucher deux développeurs supplémentaires.",
                language=Language.FRENCH,
            ),
            Segment(
                id="seg_006",
                start=150.0,
                end=180.0,
                text="Le client a demandé une démonstration pour le 15 du mois prochain.",
                language=Language.FRENCH,
            ),
            Segment(
                id="seg_007",
                start=180.0,
                end=210.0,
                text="Nous avons décidé d'utiliser une nouvelle architecture microservices pour améliorer la scalabilité.",
                language=Language.FRENCH,
            ),
            Segment(
                id="seg_008",
                start=210.0,
                end=240.0,
                text="Marie sera responsable de la coordination avec l'équipe marketing.",
                language=Language.FRENCH,
            ),
        ],
        full_text=" ".join([
            "Bienvenue à la réunion mensuelle. Nous allons discuter des progrès du projet Alpha.",
            "Le budget alloué pour ce trimestre est de 50 000 euros. Nous avons dépensé 35 000 euros jusqu'à présent.",
            "L'équipe de développement a terminé la phase 1. La phase 2 commencera la semaine prochaine.",
            "Il y a eu quelques problèmes techniques avec le serveur, mais ils ont été résolus.",
            "Pour les prochaines étapes, il faut embaucher deux développeurs supplémentaires.",
            "Le client a demandé une démonstration pour le 15 du mois prochain.",
            "Nous avons décidé d'utiliser une nouvelle architecture microservices pour améliorer la scalabilité.",
            "Marie sera responsable de la coordination avec l'équipe marketing.",
        ]),
        detected_languages=[Language.FRENCH],
    )
    
    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = TranscriptoPipeline(complexity_level="gold")
    
    # Different queries for focused summarization
    queries = [
        "Quel est le budget du projet?",
        "Quelles sont les décisions prises?",
        "Quelles sont les actions à faire?",
        "Quels sont les problèmes rencontrés?",
    ]
    
    print("\n" + "=" * 60)
    print("QUERY-FOCUSED SUMMARIZATION")
    print("=" * 60)
    
    for query in queries:
        print(f"\n📌 Query: {query}")
        print("-" * 40)
        
        # Run semantic analysis with query
        semantic_result = pipeline.analyze(transcription, query=query)
        
        # Display query-focused summary
        if semantic_result.summaries:
            for summary in semantic_result.summaries:
                if summary.query:
                    print(f"   Summary: {summary.text}")
        
        # Display related action items
        if semantic_result.action_items and "action" in query.lower():
            print("\n   Related Actions:")
            for action in semantic_result.action_items:
                print(f"      - [{action.priority}] {action.text}")
        
        # Display related decisions
        if semantic_result.decisions and "décision" in query.lower():
            print("\n   Related Decisions:")
            for decision in semantic_result.decisions:
                print(f"      - {decision.text}")
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()
