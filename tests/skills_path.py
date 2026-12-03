"""Paths to the skill files used by the tests."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEARCH_SCRIPT = ROOT / "skills" / "arxiv-research" / "scripts" / "arxiv_search.py"
