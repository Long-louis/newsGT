"""Run the FastAPI server using uv"""

import sys
import subprocess

if __name__ == "__main__":
    # Use uvicorn via uv run
    cmd = [
        sys.executable if hasattr(sys, 'executable') else "python",
        "-m", "uvicorn",
        "src.api.main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload",
        "--log-level", "info"
    ]
    
    subprocess.run(cmd)

