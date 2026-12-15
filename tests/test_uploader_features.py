"""Does this station's hs-uploader ship sigmondb.hfdl_squitter?

The batch asks the way sigmond asks (uploader_manifest.hs_uploader_features):
``hs-uploader capabilities --features`` through the service's own interpreter.
Any doubt reads as None, and None means "do not write shipped rows"."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

from hfdl_recorder import uploader_features as uf


def _runner(rc=0, out="", err="", raises=None, seen=None):
    def run(argv, **kw):
        if seen is not None:
            seen.append((argv, kw))
        if raises is not None:
            raise raises
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err)
    return run


def test_asks_the_services_own_interpreter_like_sigmond(tmp_path):
    seen = []
    py = tmp_path / "python"
    uf.hs_uploader_features(python=py, run=_runner(out="gate\n", seen=seen))
    (argv, kw), = seen
    assert argv == [str(py), "-I", "-m", "hs_uploader.cli", "capabilities", "--features"]
    assert kw["cwd"] == "/" and kw["timeout"] > 0 and kw["stdin"] is subprocess.DEVNULL


def test_feature_words_are_the_non_empty_lines():
    out = "gate\nsigmondb-hfdl-squitter\n\n  sigmondb-tar  \n"
    got = uf.hs_uploader_features(run=_runner(out=out))
    assert got == frozenset({"gate", "sigmondb-hfdl-squitter", "sigmondb-tar"})


def test_an_older_hs_uploader_offers_nothing():
    err = "hs-uploader: error: unrecognized arguments: --features"
    assert uf.hs_uploader_features(run=_runner(rc=2, err=err)) == frozenset()
    err = "argument cmd: invalid choice: 'capabilities'"
    assert uf.hs_uploader_features(run=_runner(rc=2, err=err)) == frozenset()


def test_any_other_failure_is_unknown():
    assert uf.hs_uploader_features(run=_runner(rc=1)) is None
    assert uf.hs_uploader_features(run=_runner(raises=FileNotFoundError("no venv"))) is None
    assert uf.hs_uploader_features(
        run=_runner(raises=subprocess.TimeoutExpired("python", 20))) is None


def test_ships_squitter_only_when_the_feature_is_offered():
    assert uf.ships_squitter(frozenset({"sigmondb-tar", "sigmondb-hfdl-squitter"}))
    assert not uf.ships_squitter(frozenset({"sigmondb-tar"}))
    assert not uf.ships_squitter(frozenset())
    assert not uf.ships_squitter(None)          # unknown: fail closed


def test_feature_word_matches_deploy_toml():
    import tomllib
    from pathlib import Path
    with open(Path(__file__).parents[1] / "deploy.toml", "rb") as fh:
        pipes = {p["name"]: p for p in tomllib.load(fh)["hs_uploader"]["pipeline"]}
    assert uf.SQUITTER_FEATURE in pipes["hfdl-sigmondb-squitter"]["requires_features"]
