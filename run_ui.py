#!/usr/bin/env python
"""Run the TranscriptoSense Streamlit UI."""
import subprocess
import sys


def main():
    print("=" * 50)
    print("TranscriptoSense UI")
    print("=" * 50)
    print("\nStarting Streamlit interface...")
    print("Make sure the API server is running on http://localhost:8000")
    print("\nPress Ctrl+C to stop\n")
    
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "src/ui/app.py",
        "--server.port", "8501",
        "--server.headless", "true",
    ])


if __name__ == "__main__":
    main()
