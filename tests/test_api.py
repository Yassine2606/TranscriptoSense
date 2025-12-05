"""Tests for API endpoints."""
import pytest
from fastapi.testclient import TestClient
import io


# Import will be done in fixtures to avoid import errors


@pytest.fixture
def client():
    """Create test client."""
    from src.api.main import app
    return TestClient(app)


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_root(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert data["name"] == "TranscriptoSense API"

    def test_health_check(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


class TestComplexityLevels:
    """Tests for complexity levels endpoint."""

    def test_get_levels(self, client):
        response = client.get("/api/v1/complexity-levels")
        assert response.status_code == 200
        data = response.json()
        assert "levels" in data
        assert "default" in data


class TestJobStatus:
    """Tests for job status endpoints."""

    def test_nonexistent_job(self, client):
        response = client.get("/api/v1/status/nonexistent-job-id")
        assert response.status_code == 404

    def test_nonexistent_result(self, client):
        response = client.get("/api/v1/result/nonexistent-job-id")
        assert response.status_code == 404


class TestTranscription:
    """Tests for transcription endpoints."""

    def test_transcribe_no_file(self, client):
        response = client.post("/api/v1/transcribe")
        assert response.status_code == 422  # Validation error

    def test_transcribe_empty_file(self, client):
        files = {"file": ("test.wav", io.BytesIO(b""), "audio/wav")}
        response = client.post("/api/v1/transcribe", files=files)
        # Should accept the request (validation happens later)
        assert response.status_code in [200, 400, 422]


class TestPipeline:
    """Tests for pipeline endpoints."""

    def test_pipeline_no_file(self, client):
        response = client.post("/api/v1/pipeline")
        assert response.status_code == 422

    def test_pipeline_with_params(self, client):
        files = {"file": ("test.wav", io.BytesIO(b"dummy audio content"), "audio/wav")}
        params = {"complexity_level": "bronze", "run_semantic": "false"}
        response = client.post("/api/v1/pipeline", files=files, params=params)
        # Should start processing
        assert response.status_code in [200, 400]


class TestExport:
    """Tests for export endpoints."""

    def test_export_nonexistent_job(self, client):
        response = client.post(
            "/api/v1/export/nonexistent-job",
            params={"formats": ["json"]},
        )
        assert response.status_code == 404

    def test_download_nonexistent(self, client):
        response = client.get("/api/v1/download/nonexistent-job/json")
        assert response.status_code == 404
