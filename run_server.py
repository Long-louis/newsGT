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
    
    try:
        result = subprocess.run(cmd, check=False)
        # Exit with the same code as the subprocess
        sys.exit(result.returncode)
    except KeyboardInterrupt:
        # Handle Ctrl+C gracefully
        print("\nServer stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error starting server: {e}")
        sys.exit(1)

