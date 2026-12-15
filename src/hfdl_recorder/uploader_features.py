"""What this station's hs-uploader ships, asked the way sigmond asks.

sigmond renders a pipeline only when the installed hs-uploader offers every
word in its ``requires_features`` (deploy.toml).  That gates the pipeline,
not the write: rows for a pipeline sigmond never rendered sit in
``pending_uploads`` and nothing drains them.  So the squitter batch asks
before it writes shipped ``sigmondb.hfdl_squitter`` rows.

The question is sigmond's own (``uploader_manifest.hs_uploader_features``,
hs-uploader spec section 7.2): ``hs-uploader capabilities --features``, run
through the service's interpreter as ``python -I -m hs_uploader.cli`` from
``cwd="/"``.  One word per non-empty line.  The answer about
``SQUITTER_FEATURE`` takes one of three values:

- PRESENT: the list names it.
- ABSENT: the list was read and lacks it, or exit 2 names the flag or
  subcommand as unknown (an hs-uploader older than the question).
- UNKNOWN: the probe itself failed (timeout, permission, missing venv, any
  other exit); ``cause`` says how.  That says nothing about the uploader.

The squitter unit runs SCHED_IDLE at Nice 19 and the child inherits both,
so a loaded host can take a while to answer: hence 60 s.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

HS_UPLOADER_PYTHON = Path("/opt/hs-uploader/venv/bin/python")
SQUITTER_FEATURE = "sigmondb-hfdl-squitter"
TIMEOUT_S = 60


PRESENT, ABSENT, UNKNOWN = "present", "absent", "unknown"


@dataclass(frozen=True)
class FeatureProbe:
    features: Optional[frozenset]   # None: the probe failed
    cause: str = ""                 # why it failed

    @property
    def squitter(self) -> str:
        if self.features is None:
            return UNKNOWN
        return PRESENT if SQUITTER_FEATURE in self.features else ABSENT


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def probe(python: Path = HS_UPLOADER_PYTHON, *,
          run: Callable = subprocess.run) -> FeatureProbe:
    """Ask the installed hs-uploader which features it offers."""
    try:
        r = run([str(python), "-I", "-m", "hs_uploader.cli",
                 "capabilities", "--features"],
                capture_output=True, text=True, timeout=TIMEOUT_S, cwd="/",
                stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return FeatureProbe(None, f"hs-uploader probe timed out after {TIMEOUT_S} s")
    except (OSError, subprocess.SubprocessError) as exc:
        return FeatureProbe(None, f"cannot run {python}: {exc}")
    err = r.stderr or ""
    if r.returncode == 2 and ("unrecognized arguments" in err
                              or "invalid choice" in err):
        return FeatureProbe(frozenset())
    if r.returncode != 0:
        return FeatureProbe(None, f"hs-uploader probe exit {r.returncode}: "
                                  f"{_last_line(err)}")
    return FeatureProbe(frozenset(w.strip() for w in (r.stdout or "").splitlines()
                                  if w.strip()))
