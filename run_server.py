"""
Simple script to run the API server
"""
import uvicorn
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

if __name__ == "__main__":
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))

    print("=" * 80)
    print("  CANDIDATE-JD MATCHING SYSTEM")
    print("=" * 80)
    print(f"\nStarting API server on http://{host}:{port}")
    print(f"Interactive docs: http://{host}:{port}/docs")
    print(f"API status: http://{host}:{port}/status")
    print("\nPress CTRL+C to stop the server\n")

    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )
