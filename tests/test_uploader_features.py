"""Does this station's hs-uploader ship sigmondb.hfdl_squitter?

The batch asks the way sigmond asks (uploader_manifest.hs_uploader_features):
``hs-uploader capabilities --features`` through the service's own interpreter.
Three answers: present, absent (the list was read and the word is missing,
or the hs-uploader predates the question), unknown (the probe itself
failed; the probe says why)."""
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
    uf.probe(python=py, run=_runner(out="gate\n", seen=seen))
    (argv, kw), = seen
    assert argv == [str(py), "-I", "-m", "hs_uploader.cli", "capabilities", "--features"]
    assert kw["cwd"] == "/" and kw["stdin"] is subprocess.DEVNULL


def test_the_probe_allows_a_slow_idle_class_host_60_s():
    """The squitter unit runs SCHED_IDLE, Nice 19; the child inherits it."""
    seen = []
    uf.probe(run=_runner(seen=seen))
    assert uf.TIMEOUT_S == 60 and seen[0][1]["timeout"] == 60


def test_feature_words_are_the_non_empty_lines():
    out = "gate\nsigmondb-hfdl-squitter\n\n  sigmondb-tar  \n"
    p = uf.probe(run=_runner(out=out))
    assert p.features == frozenset({"gate", "sigmondb-hfdl-squitter", "sigmondb-tar"})
    assert p.squitter == uf.PRESENT


def test_a_list_without_the_word_is_absent():
    p = uf.probe(run=_runner(out="gate\nsigmondb-tar\n"))
    assert p.squitter == uf.ABSENT


def test_an_older_hs_uploader_is_absent():
    err = "hs-uploader: error: unrecognized arguments: --features"
    assert uf.probe(run=_runner(rc=2, err=err)).squitter == uf.ABSENT
    err = "argument cmd: invalid choice: 'capabilities'"
    assert uf.probe(run=_runner(rc=2, err=err)).squitter == uf.ABSENT


def test_a_failed_probe_is_unknown_and_names_its_cause():
    cases = [
        (_runner(raises=FileNotFoundError(2, "No such file", "/opt/x/python")), "no such file"),
        (_runner(raises=PermissionError(13, "Permission denied")), "permission denied"),
        (_runner(raises=subprocess.TimeoutExpired("python", 60)), "timed out after 60 s"),
        (_runner(rc=1, err="Traceback ...\nModuleNotFoundError: No module named "
                           "'hs_uploader'\n"), "modulenotfounderror"),
    ]
    for run, cause in cases:
        p = uf.probe(run=run)
        assert p.features is None and p.squitter == uf.UNKNOWN
        assert cause in p.cause.lower(), p.cause


def test_feature_word_matches_deploy_toml():
    import tomllib
    from pathlib import Path
    with open(Path(__file__).parents[1] / "deploy.toml", "rb") as fh:
        pipes = {p["name"]: p for p in tomllib.load(fh)["hs_uploader"]["pipeline"]}
    assert uf.SQUITTER_FEATURE in pipes["hfdl-sigmondb-squitter"]["requires_features"]
