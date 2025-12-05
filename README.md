# TranscriptoSense

🎙️ Production-ready automatic transcription and semantic analysis pipeline for French, Arabic, and Moroccan Darija audio.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

### Audio Processing
- **Voice Activity Detection (VAD)**: Silero VAD for accurate speech detection
- **Speaker Diarization**: pyannote.audio for multi-speaker identification
- **Noise Reduction**: Spectral gating for cleaner audio

### Speech Recognition
- **Multilingual ASR**: French, Arabic, and Darija support using OpenAI Whisper
- **API Mode**: Use Groq API (free, fast) - no heavy model downloads needed
- **Code-Switching**: Handle mixed French-Arabic conversations
- **Word-Level Timestamps**: Precise timing for each word
- **Text Normalization**: Smart number and date formatting

### Semantic Analysis
- **Topic Detection**: Embedding-based topic clustering
- **Named Entity Recognition (NER)**: Identify people, organizations, locations
- **Keyword Extraction**: KeyBERT and TF-IDF methods
- **Sentiment Analysis**: Multilingual sentiment classification
- **Action Items**: Automatic task and decision extraction
- **Summarization**: Extractive and abstractive summaries

### Export Options
- **JSON**: Complete structured output
- **DOCX**: Formatted Word documents
- **PDF**: Print-ready reports
- **CSV**: Action items and decisions
- **ICS**: Calendar events for action items

## Quick Start

### Prerequisites

- Python 3.10 or higher
- ffmpeg (for audio processing)
- CUDA-compatible GPU (optional, for faster processing)

### Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/TranscriptoSense.git
cd TranscriptoSense

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Download spaCy French model
python -m spacy download fr_core_news_lg

# Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Required: API Keys & Model Access

#### Step 1: Create Environment File

```bash
cp .env.example .env
```

#### Step 2: Get Hugging Face Token (Required for Speaker Diarization)

1. Create account at [huggingface.co](https://huggingface.co/join)
2. Go to [Settings → Access Tokens](https://huggingface.co/settings/tokens)
3. Create a new token with "Read" permissions
4. Add to your `.env` file: `HF_TOKEN=hf_your_token_here`

#### Step 3: Accept Pyannote Model Licenses (Required)

You **MUST** accept the license for each of these models (click "Agree and access"):

- 🔗 [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- 🔗 [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
- 🔗 [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

#### Step 4: Get Groq API Key (Recommended for Fast Transcription)

1. Sign up FREE at [console.groq.com](https://console.groq.com)
2. Create an API key
3. Add to your `.env` file: `GROQ_API_KEY=gsk_your_key_here`

> **Note**: Groq offers 10,000+ free minutes/month. Without it, the system falls back to HuggingFace Inference API (slower but free).

### Running the Application

```bash
# Start the API server
python run_server.py

# Start the Streamlit UI (in another terminal)
python run_ui.py
```

Then open http://localhost:8501 in your browser.

## Project Structure

```
TranscriptoSense/
├── src/
│   ├── core/           # Core pipeline and models
│   │   ├── config.py   # Configuration management
│   │   ├── models.py   # Pydantic data models
│   │   └── pipeline.py # Main pipeline orchestrator
│   ├── audio/          # Audio processing
│   │   ├── vad.py      # Voice Activity Detection
│   │   ├── diarization.py  # Speaker Diarization
│   │   └── processor.py    # Audio preprocessing
│   ├── asr/            # Speech recognition
│   │   ├── engine.py   # Whisper ASR engine
│   │   └── normalizer.py   # Text normalization
│   ├── semantic/       # Semantic analysis
│   │   ├── analyzer.py # Main analyzer
│   │   ├── topics.py   # Topic detection
│   │   ├── keywords.py # Keyword extraction
│   │   ├── ner.py      # Named entity recognition
│   │   ├── sentiment.py    # Sentiment analysis
│   │   ├── actions.py  # Action/decision extraction
│   │   ├── summarization.py    # Summarization
│   │   └── relations.py    # Relation extraction
│   ├── export/         # Export handlers
│   │   └── exporter.py # Multi-format exporter
│   ├── api/            # FastAPI backend
│   │   └── main.py     # API endpoints
│   ├── ui/             # Streamlit frontend
│   │   └── app.py      # UI application
│   └── utils/          # Utilities
│       └── helpers.py  # Helper functions
├── config/
│   └── pipeline.yaml   # Pipeline configuration
├── tests/              # Test suite
├── examples/           # Usage examples
├── requirements.txt    # Python dependencies
├── pyproject.toml      # Project configuration
└── README.md           # This file
```

## Configuration

### Complexity Levels

Edit `config/pipeline.yaml` to configure processing levels:

| Level | Description | Features |
|-------|-------------|----------|
| **Bronze** | Baseline | Basic ASR + rule-based extraction |
| **Silver** | Standard | Diarization + embeddings + NER |
| **Gold** | Advanced | SRL/SVO + fine-tuned classifiers |
| **Platinum** | Enterprise | Streaming + drift detection |

### Example Configuration

```yaml
default_level: silver

levels:
  silver:
    audio:
      vad_enabled: true
      diarization_enabled: true
      noise_reduction: true
    asr:
      model: "openai/whisper-medium"
      languages: ["fr", "ar"]
    semantic:
      topic_detection: true
      sentiment_analysis: true
      summarization: true
```

## API Usage

### Python SDK

```python
from src.core.pipeline import TranscriptoPipeline

# Initialize pipeline
pipeline = TranscriptoPipeline(complexity_level="silver")

# Process audio file
result = pipeline.process("meeting.wav", run_semantic=True)

# Access results
print(result.transcription.full_text)
print(f"Detected {len(result.transcription.speakers)} speakers")

# Export to multiple formats
exports = pipeline.export(result, formats=["json", "docx", "pdf"])
```

### REST API

```bash
# Upload and process audio
curl -X POST "http://localhost:8000/api/v1/pipeline" \
  -F "file=@meeting.wav" \
  -F "complexity_level=silver"

# Check job status
curl "http://localhost:8000/api/v1/status/{job_id}"

# Get results
curl "http://localhost:8000/api/v1/result/{job_id}"

# Export to DOCX
curl -X POST "http://localhost:8000/api/v1/export/{job_id}?formats=docx"
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_api.py -v
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Format code
black src tests
isort src tests

# Lint code
flake8 src tests

# Type check
mypy src
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `HF_TOKEN` | Hugging Face API token ([get here](https://huggingface.co/settings/tokens)) | Yes |
| `GROQ_API_KEY` | Groq API key ([get here](https://console.groq.com)) | Recommended |
| `ASR_PROVIDER` | `api` (recommended) or `local` | No (default: `api`) |
| `DEVICE` | `cpu`, `cuda`, or `auto` | No (default: `cpu`) |
| `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | No (default: `INFO`) |

## Known Limitations

- Arabic NER requires additional models (spaCy Arabic not fully supported)
- Streaming mode is experimental
- Large audio files (>1 hour) may require chunking

## Troubleshooting

### Common Issues

1. **"403 Access to model is restricted"**
   - You need to accept the pyannote model licenses on HuggingFace
   - Visit these links and click "Agree and access":
     - https://huggingface.co/pyannote/speaker-diarization-3.1
     - https://huggingface.co/pyannote/segmentation-3.0
     - https://huggingface.co/pyannote/speaker-diarization-community-1

2. **"HF_TOKEN not found"**
   - Create a `.env` file from `.env.example`
   - Add your HuggingFace token: `HF_TOKEN=hf_your_token`

3. **Transcription returns French for Arabic audio**
   - Make sure "Auto-détection" is selected in the UI language dropdown
   - Or explicitly select "Arabe" for Arabic audio

4. **"torchcodec" warnings**
   - These are non-critical warnings on Windows
   - The system uses torchaudio as a fallback

5. **CUDA out of memory**
   - Set `DEVICE=cpu` in your `.env` file
   - Or use `ASR_PROVIDER=api` to avoid loading local models

6. **ffmpeg not found**
   - Install ffmpeg: https://ffmpeg.org/download.html
   - Add to PATH (Windows: add `ffmpeg\bin` to system PATH)

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for ASR
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) for diarization
- [Hugging Face](https://huggingface.co/) for transformer models
