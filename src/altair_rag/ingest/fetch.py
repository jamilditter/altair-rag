"""Get the Altair source tree (docs + gallery examples) at a pinned git ref."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..config import Settings


def ensure_repo(s: Settings, force: bool = False) -> Path:
    dest = s.repo_dir
    marker = dest / ".rag_ref"
    if dest.exists() and marker.exists() and marker.read_text().strip() == s.altair_ref and not force:
        return dest
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", s.altair_ref, s.altair_repo_url, str(dest)],
        check=True,
    )
    marker.write_text(s.altair_ref)
    return dest
