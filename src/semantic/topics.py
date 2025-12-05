"""Topic detection module."""
from __future__ import annotations

import uuid
from typing import Any, Optional

import numpy as np
from loguru import logger

from src.core.models import Topic, TranscriptionResult


class TopicDetector:
    """Topic detection using embeddings and clustering."""

    def __init__(
        self,
        method: str = "embeddings",
        model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str = "auto",
        num_topics: int = 5,
    ):
        """
        Initialize topic detector.

        Args:
            method: Detection method (embeddings, clustering)
            model: Embedding model to use
            device: Device for inference
            num_topics: Number of topics to detect
        """
        self.method = method
        self.model_name = model
        self.device = self._resolve_device(device)
        self.num_topics = num_topics

        self._embedder: Optional[Any] = None
        self._clusterer: Optional[Any] = None

        logger.info(f"TopicDetector initialized with method: {method}")

    def _resolve_device(self, device: str) -> str:
        """Resolve device string."""
        if device == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def _load_embedder(self) -> None:
        """Load sentence embedder."""
        if self._embedder is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            logger.info(f"Sentence embedder loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load embedder: {e}")

    def detect(self, transcription: TranscriptionResult) -> list[Topic]:
        """
        Detect topics in transcription.

        Args:
            transcription: Transcription result

        Returns:
            List of detected topics
        """
        if len(transcription.segments) < 2:
            return []

        if self.method == "clustering":
            return self._detect_clustering(transcription)
        else:
            return self._detect_embeddings(transcription)

    def _detect_embeddings(self, transcription: TranscriptionResult) -> list[Topic]:
        """Detect topics using sentence embeddings."""
        self._load_embedder()

        if self._embedder is None:
            return self._detect_simple(transcription)

        try:
            # Get segment texts
            texts = [seg.text for seg in transcription.segments]

            # Generate embeddings
            embeddings = self._embedder.encode(texts)

            # Simple clustering using cosine similarity
            from sklearn.cluster import KMeans
            from sklearn.feature_extraction.text import TfidfVectorizer

            # Determine number of clusters
            n_clusters = min(self.num_topics, len(texts) // 3 + 1)
            if n_clusters < 2:
                return self._detect_simple(transcription)

            # Cluster embeddings
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)

            # Extract topics from clusters
            topics = []
            for cluster_id in range(n_clusters):
                cluster_indices = np.where(labels == cluster_id)[0]
                cluster_texts = [texts[i] for i in cluster_indices]
                cluster_segments = [transcription.segments[i].id for i in cluster_indices]

                # Get keywords for this cluster
                keywords = self._extract_cluster_keywords(cluster_texts)

                if keywords:
                    topic_label = " / ".join(keywords[:3])
                else:
                    topic_label = f"Topic {cluster_id + 1}"

                topics.append(
                    Topic(
                        id=str(uuid.uuid4())[:8],
                        label=topic_label,
                        keywords=keywords,
                        segments=cluster_segments,
                        confidence=len(cluster_indices) / len(texts),
                    )
                )

            return topics

        except Exception as e:
            logger.error(f"Embedding-based topic detection failed: {e}")
            return self._detect_simple(transcription)

    def _detect_clustering(self, transcription: TranscriptionResult) -> list[Topic]:
        """Detect topics using advanced clustering."""
        # Same as embeddings for now, can be extended with BERTopic, etc.
        return self._detect_embeddings(transcription)

    def _detect_simple(self, transcription: TranscriptionResult) -> list[Topic]:
        """Simple topic detection using TF-IDF."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.decomposition import NMF

            texts = [seg.text for seg in transcription.segments]

            if len(texts) < 3:
                return []

            # TF-IDF
            vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words=None,  # Handle multilingual
                ngram_range=(1, 2),
            )
            tfidf = vectorizer.fit_transform(texts)

            # NMF for topic modeling
            n_topics = min(self.num_topics, len(texts) // 2)
            if n_topics < 1:
                return []

            nmf = NMF(n_components=n_topics, random_state=42)
            topic_distributions = nmf.fit_transform(tfidf)

            # Get topic keywords
            feature_names = vectorizer.get_feature_names_out()
            topics = []

            for topic_idx, topic_weights in enumerate(nmf.components_):
                top_indices = topic_weights.argsort()[-5:][::-1]
                keywords = [feature_names[i] for i in top_indices]

                # Find segments with this topic
                segment_ids = []
                for seg_idx, dist in enumerate(topic_distributions):
                    if dist[topic_idx] > 0.1:  # Threshold
                        segment_ids.append(transcription.segments[seg_idx].id)

                topics.append(
                    Topic(
                        id=str(uuid.uuid4())[:8],
                        label=" / ".join(keywords[:3]),
                        keywords=keywords,
                        segments=segment_ids,
                        confidence=float(topic_weights.max()),
                    )
                )

            return topics

        except Exception as e:
            logger.error(f"Simple topic detection failed: {e}")
            return []

    def _extract_cluster_keywords(
        self,
        texts: list[str],
        top_k: int = 5,
    ) -> list[str]:
        """Extract keywords from a cluster of texts."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            if len(texts) < 2:
                return texts[0].split()[:top_k] if texts else []

            vectorizer = TfidfVectorizer(
                max_features=100,
                ngram_range=(1, 2),
            )
            tfidf = vectorizer.fit_transform(texts)

            # Sum TF-IDF scores across documents
            scores = np.array(tfidf.sum(axis=0)).flatten()
            feature_names = vectorizer.get_feature_names_out()

            # Get top keywords
            top_indices = scores.argsort()[-top_k:][::-1]
            return [feature_names[i] for i in top_indices]

        except Exception:
            return []
