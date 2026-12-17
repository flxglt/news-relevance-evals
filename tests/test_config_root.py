from __future__ import annotations

from pathlib import Path

from newsrel.config import REPO_ROOT, resolve_root


def test_default_root_is_the_repo_checkout() -> None:
    assert resolve_root({}) == Path(__file__).resolve().parents[1]
    assert resolve_root({}) == REPO_ROOT
    assert (resolve_root({}) / "config" / "models.yaml").is_file()


def test_nre_root_overrides_default(tmp_path: Path) -> None:
    assert resolve_root({"NRE_ROOT": str(tmp_path)}) == tmp_path.resolve()


def test_blank_nre_root_falls_back_to_default() -> None:
    assert resolve_root({"NRE_ROOT": "  "}) == resolve_root({})


def test_nre_root_and_ledger_path_are_read_in_a_fresh_interpreter(tmp_path: Path) -> None:
    import subprocess
    import sys

    (tmp_path / "config").mkdir()
    (tmp_path / "prompts").mkdir()
    code = "from newsrel.config import REPO_ROOT, CONFIG_DIR;print(REPO_ROOT);print(CONFIG_DIR)"
    import os

    env = {**os.environ, "NRE_ROOT": str(tmp_path)}
    env.pop("NEWSREL_CONFIG_DIR", None)
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout.split()
    assert out == [str(tmp_path.resolve()), str(tmp_path.resolve() / "config")]
