"""Script to run the FastAPI server"""

import uvicorn

from src.config import load_config

if __name__ == "__main__":
    uvicorn.run("src.api.main:app", **load_config()["api"])
