"""
Example: API Client Usage

This script demonstrates how to interact with the TranscriptoSense API.
"""
import asyncio
import time
from pathlib import Path

import httpx


API_BASE_URL = "http://localhost:8000"


async def main():
    print("TranscriptoSense API Client Example")
    print("=" * 50)
    
    async with httpx.AsyncClient(timeout=300.0) as client:
        # 1. Health check
        print("\n1. Health Check")
        response = await client.get(f"{API_BASE_URL}/api/v1/health")
        print(f"   Status: {response.json()}")
        
        # 2. Get complexity levels
        print("\n2. Available Complexity Levels")
        response = await client.get(f"{API_BASE_URL}/api/v1/complexity-levels")
        levels = response.json()
        for name, info in levels.get("levels", {}).items():
            print(f"   - {name}: {info.get('description', '')[:50]}...")
        
        # 3. Upload and process audio (if file exists)
        audio_path = Path("examples/sample_audio.wav")
        
        if audio_path.exists():
            print(f"\n3. Processing Audio: {audio_path}")
            
            with open(audio_path, "rb") as f:
                files = {"file": (audio_path.name, f, "audio/wav")}
                params = {
                    "complexity_level": "silver",
                    "run_semantic": True,
                }
                
                response = await client.post(
                    f"{API_BASE_URL}/api/v1/pipeline",
                    files=files,
                    params=params,
                )
                
                if response.status_code == 200:
                    result = response.json()
                    job_id = result["job_id"]
                    print(f"   Job started: {job_id}")
                    
                    # Poll for completion
                    print("   Waiting for completion...")
                    while True:
                        status_response = await client.get(
                            f"{API_BASE_URL}/api/v1/status/{job_id}"
                        )
                        status = status_response.json()
                        
                        if status["status"] == "completed":
                            print(f"   ✅ Completed in {status['processing_time']:.2f}s")
                            break
                        elif status["status"] == "failed":
                            print(f"   ❌ Failed: {status.get('errors', [])}")
                            break
                        else:
                            print(f"   ... {status['status']}")
                            await asyncio.sleep(2)
                    
                    # Get result
                    if status["status"] == "completed":
                        result_response = await client.get(
                            f"{API_BASE_URL}/api/v1/result/{job_id}"
                        )
                        full_result = result_response.json()
                        
                        print("\n4. Results Summary")
                        if full_result.get("transcription"):
                            t = full_result["transcription"]
                            print(f"   Duration: {t.get('audio_duration', 0):.1f}s")
                            print(f"   Segments: {len(t.get('segments', []))}")
                            print(f"   Text preview: {t.get('full_text', '')[:100]}...")
                        
                        if full_result.get("semantic"):
                            s = full_result["semantic"]
                            print(f"   Keywords: {len(s.get('keywords', []))}")
                            print(f"   Entities: {len(s.get('entities', []))}")
                            print(f"   Actions: {len(s.get('action_items', []))}")
                        
                        # Export
                        print("\n5. Exporting Results")
                        export_response = await client.post(
                            f"{API_BASE_URL}/api/v1/export/{job_id}",
                            params={"formats": ["json", "docx"]},
                        )
                        if export_response.status_code == 200:
                            exports = export_response.json()
                            for fmt, url in exports.get("files", {}).items():
                                print(f"   {fmt}: {url}")
                else:
                    print(f"   Error: {response.text}")
        else:
            print("\n3. Skipping audio processing (no sample file)")
            print(f"   Create {audio_path} to test audio processing")
        
        # Demo with mock data
        print("\n6. API Endpoints Available:")
        print("   POST /api/v1/transcribe - Transcribe audio")
        print("   POST /api/v1/analyze - Run semantic analysis")
        print("   POST /api/v1/pipeline - Full pipeline")
        print("   GET  /api/v1/status/{job_id} - Check job status")
        print("   GET  /api/v1/result/{job_id} - Get results")
        print("   POST /api/v1/export/{job_id} - Export results")
        print("   GET  /api/v1/download/{job_id}/{format} - Download export")
    
    print("\n✅ Done!")


if __name__ == "__main__":
    asyncio.run(main())
