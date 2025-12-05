#!/usr/bin/env python
"""Run the TranscriptoSense API server."""
import uvicorn

from src.core.config import get_config


def main():
    config = get_config()
    
    print("=" * 50)
    print("TranscriptoSense API Server")
    print("=" * 50)
    print(f"Host: {config.server.host}")
    print(f"Port: {config.server.port}")
    print(f"Default complexity: {config.default_level}")
    print("=" * 50)
    print("\nAPI Documentation: http://localhost:8000/docs")
    print("Health Check: http://localhost:8000/api/v1/health")
    print("\nPress Ctrl+C to stop\n")
    
    uvicorn.run(
        "src.api.main:app",
        host=config.server.host,
        port=config.server.port,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    main()
