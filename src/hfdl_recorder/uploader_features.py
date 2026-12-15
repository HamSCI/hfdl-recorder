"""What this station's hs-uploader ships, asked the way sigmond asks.

sigmond renders a pipeline only when the installed hs-uploader offers every
word in its ``requires_features`` (deploy.toml).  That gates the pipeline,
not the write: rows for a pipeline sigmond never rendered sit in
``pending_uploads`` and nothing drains them.  So the squitter batch writes
its shipped ``sigmondb.hfdl_squitter`` rows only when hs-uploader offers
``SQUITTER_FEATURE``.

The question is sigmond's own (``uploader_manifest.hs_uploader_features``,
hs-uploader spec section 7.2): ``hs-uploader capabilities --features``, run
through the service's interpreter as ``python -I -m hs_uploader.cli`` from
``cwd="/"``.  The answer reads the same way: one word per non-empty line; exit
2 naming the flag or subcommand as unknown (an older hs-uploader) reads as
no words; any other failure, a timeout or a missing venv reads as None,
unknown.  Unknown never ships.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Optional

HS_UPLOADER_PYTHON = Path("/opt/hs-uploader/venv/bin/python")
SQUITTER_FEATURE = "sigmondb-hfdl-squitter"
TIMEOUT_S = 20


def hs_uploader_features(python: Path = HS_UPLOADER_PYTHON, *,
                         run: Callable = subprocess.run) -> Optional[frozenset]:
    """The feature words the installed hs-uploader offers, or None when
    the probe fails."""
    try:
        r = run([str(python), "-I", "-m", "hs_uploader.cli",
                 "capabilities", "--features"],
                capture_output=True, text=True, timeout=TIMEOUT_S, cwd="/",
                stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    err = r.stderr or ""
    if r.returncode == 2 and ("unrecognized arguments" in err
                              or "invalid choice" in err):
        return frozenset()
    if r.returncode != 0:
        return None
    return frozenset(w.strip() for w in (r.stdout or "").splitlines() if w.strip())


def ships_squitter(features: Optional[frozenset]) -> bool:
    """True only when hs-uploader is known to offer SQUITTER_FEATURE."""
    return features is not None and SQUITTER_FEATURE in features
