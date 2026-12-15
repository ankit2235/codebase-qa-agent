import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

load_dotenv(PROJECT_ROOT / ".env")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_key(name: str) -> str:
    """Return a secret from the environment (.env), or fail with a clear message."""
    key = os.getenv(name)
    if not key:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and add your key.")
    return key
