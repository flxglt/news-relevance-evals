"""Clean-room scan: fail if any private term appears in tracked text files.

Terms come from `.cleanroom.local.txt` (gitignored, one per line) or the `CLEANROOM_TERMS`
env var (comma or newline separated). With neither present the scan skips.
The list is never committed.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_PREFIXES = ("data/", "labeling/batches/", "evals/recordings/")
MAX_BYTES = 2_000_000


def load_terms(root: Path = ROOT, env: dict[str, str] | None = None) -> list[str]:
    env = dict(os.environ) if env is None else env
    raw: list[str] = []
    local = root / ".cleanroom.local.txt"
    if local.is_file():
        raw.extend(local.read_text(encoding="utf-8").splitlines())
    raw.extend(re.split(r"[,\n]", env.get("CLEANROOM_TERMS", "")))
    return sorted({t.strip() for t in raw if t.strip() and not t.strip().startswith("#")})


def tracked_files(root: Path = ROOT) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
    ).stdout.decode()
    return [root / p for p in out.split("\0") if p and not p.startswith(EXCLUDED_PREFIXES)]


def scan(files: list[Path], terms: list[str], root: Path = ROOT) -> list[str]:
    patterns = [(t, re.compile(re.escape(t), re.IGNORECASE)) for t in terms]
    hits: list[str] = []
    for f in files:
        try:
            if not f.is_file() or f.stat().st_size > MAX_BYTES:
                continue
            text = f.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable
        rel = f.relative_to(root)
        for lineno, line in enumerate(text.splitlines(), 1):
            hits.extend(f"{rel}:{lineno}" for _, p in patterns if p.search(line))
    return hits


def test_scan_finds_planted_term(tmp_path: Path) -> None:
    f = tmp_path / "note.md"
    f.write_text("fine line\nthis has a Secret-Term inside\n", encoding="utf-8")
    assert scan([f], ["secret-term"], root=tmp_path) == ["note.md:2"]


def test_scan_clean_file_has_no_hits(tmp_path: Path) -> None:
    f = tmp_path / "ok.md"
    f.write_text("nothing here\n", encoding="utf-8")
    assert scan([f], ["secret-term"], root=tmp_path) == []


def test_scan_skips_binary(tmp_path: Path) -> None:
    f = tmp_path / "b.bin"
    f.write_bytes(b"\xff\xfe\x00secret-term")
    assert scan([f], ["secret-term"], root=tmp_path) == []


def test_load_terms_from_env_and_file(tmp_path: Path) -> None:
    (tmp_path / ".cleanroom.local.txt").write_text("# comment\nalpha\n", encoding="utf-8")
    assert load_terms(tmp_path, {"CLEANROOM_TERMS": "beta, gamma"}) == ["alpha", "beta", "gamma"]


def test_planted_term_in_tracked_file_is_reported(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "doc.md").write_text("mentions Planted-Term here\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.jsonl").write_text("planted-term\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    terms = load_terms(tmp_path, {"CLEANROOM_TERMS": "planted-term"})
    assert scan(tracked_files(tmp_path), terms, root=tmp_path) == ["doc.md:1"]


def test_load_terms_empty(tmp_path: Path) -> None:
    assert load_terms(tmp_path, {}) == []


def test_repo_is_clean() -> None:
    terms = load_terms()
    if not terms:
        pytest.skip("no clean-room terms configured")
    hits = scan(tracked_files(), terms)
    assert not hits, f"clean-room terms found at: {hits}"
