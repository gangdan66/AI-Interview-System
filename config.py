import os
from pathlib import Path


def _load_dotenv() -> None:
    """Load KEY=value pairs from .env if present (no extra dependencies)."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv()

JOBS = {
    1: "软件开发工程师",
    2: "数据分析师",
    3: "产品经理",
    4: "市场营销",
    5: "人工智能工程师",
}

# Set via environment or .env file — never commit real keys to git.
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
