"""hfdl-recorder CLI entry point.

Subcommands:
    inventory   — contract v0.4 JSON inventory
    validate    — contract v0.4 config validation
    version     — version + git block
    daemon      — long-running supervisor of per-band dumphfdl subprocesses
    status      — health check
    label-check — compare HFDL UTC labels with hf-timestd's
    storage     — `storage expire` (contract 17.7): local squitter_timing retention
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Optional


def _resolve_log_level() -> int:
    """Resolve log level per contract v0.4 §11 precedence.

    1. --log-level CLI flag (handled by caller, not here)
    2. HFDL_RECORDER_LOG_LEVEL env var
    3. CLIENT_LOG_LEVEL env var
    4. Default: INFO
    """
    for env_key in ("HFDL_RECORDER_LOG_LEVEL", "CLIENT_LOG_LEVEL"):
        val = os.environ.get(env_key, "").upper().strip()
        if val and hasattr(logging, val):
            return getattr(logging, val)
    return logging.INFO


def _install_sighup_handler() -> None:
    """Re-read log level from env on SIGHUP (contract v0.4 §11)."""
    def _on_sighup(signum, frame):
        level = _resolve_log_level()
        logging.getLogger().setLevel(level)
        logging.getLogger(__name__).info(
            "SIGHUP: log level set to %s", logging.getLevelName(level)
        )
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _on_sighup)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hfdl-recorder",
        description="HFDL recorder for ka9q-radio (one dumphfdl per band)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    def _add_common(sub):
        sub.add_argument(
            "--config", type=Path, default=None,
            help="Path to hfdl-recorder-config.toml",
        )
        sub.add_argument(
            "--log-level", default=None,
            help="Override log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
        )

    def _add_instance(sub):
        sub.add_argument(
            "--instance", default=None,
            help="receiver instance keyed by reporter (AC0G-B1A): reads "
                 "/etc/hfdl-recorder/<instance>.toml",
        )

    sub_inv = subparsers.add_parser("inventory", help="Contract v0.4 inventory")
    sub_inv.add_argument("--json", action="store_true", default=True)
    _add_common(sub_inv)
    _add_instance(sub_inv)

    sub_val = subparsers.add_parser("validate", help="Contract v0.4 validation")
    sub_val.add_argument("--json", action="store_true", default=True)
    _add_common(sub_val)
    _add_instance(sub_val)

    sub_ver = subparsers.add_parser("version", help="Version info")
    sub_ver.add_argument("--json", action="store_true", default=True)
    _add_common(sub_ver)

    sub_daemon = subparsers.add_parser("daemon", help="Run recorder daemon")
    sub_daemon.add_argument(
        "--instance", default=None,
        help="Reporter-ID instance (loads /etc/hfdl-recorder/<instance>.toml "
             "when present; falls back to shared config otherwise). "
             "See sigmond's MULTI-INSTANCE-ARCHITECTURE.md §6.",
    )
    sub_daemon.add_argument(
        "--radiod-id", default=None,
        help="ID of the [[radiod]] block to use",
    )
    _add_common(sub_daemon)

    sub_status = subparsers.add_parser("status", help="Health check")
    _add_common(sub_status)

    # Configuration interview (CONTRACT-v0.5 §14).
    sub_cfg = subparsers.add_parser(
        "config",
        help="initialize or edit hfdl-recorder configuration",
    )
    cfg_sub = sub_cfg.add_subparsers(dest="config_command")

    sub_init = cfg_sub.add_parser(
        "init", help="write a fresh hfdl-recorder-config.toml from template")
    sub_init.add_argument("--reconfig", action="store_true",
                          help="overwrite existing config")
    sub_init.add_argument("--non-interactive", action="store_true",
                          help="use env-var defaults, do not prompt")
    sub_init.add_argument("--instance", default=None,
                          help="receiver instance keyed by reporter (AC0G-B1A); "
                               "writes /etc/hfdl-recorder/<instance>.toml with "
                               "[instance] reporter_id and only that "
                               "receiver's radiod (default: $SIGMOND_INSTANCE)")
    sub_init.add_argument("--reporter-id", default=None,
                          help="the receiver's reporter id (AC0G/B1A); default "
                               "$STATION_REPORTER_ID when its key is the instance")
    sub_init.add_argument("--radiod-status", default=None,
                          help="the receiver's radiod status name; default "
                               "$SIGMOND_RADIOD_STATUS")
    _add_common(sub_init)

    sub_edit = cfg_sub.add_parser(
        "edit", help="review and update an existing config")
    sub_edit.add_argument("--non-interactive", action="store_true",
                          help="show current values, do not prompt")
    sub_edit.add_argument("--radiod-id", default=None,
                          help="focus edits on a specific [[radiod]] block")
    _add_common(sub_edit)
    _add_instance(sub_edit)

    # CLIENT-CONTRACT §14 JSON-roundtrip surface.  Sigmond's in-TUI
    # Textual config wizard requires `show --json` + `apply --json -`;
    # without them sigmond falls back to whiptail.  See configurator.
    sub_show = cfg_sub.add_parser(
        "show", help="emit current config (TOML→JSON) on stdout")
    sub_show.add_argument("--json", action="store_true", default=True)
    sub_show.add_argument("--defaults", action="store_true",
                          help="merge DEFAULTS into the output")
    _add_common(sub_show)
    _add_instance(sub_show)

    sub_apply = cfg_sub.add_parser(
        "apply", help="apply a JSON payload (from stdin) to the config")
    sub_apply.add_argument("--json", action="store_true", default=True)
    sub_apply.add_argument("input", nargs="?", default="-",
                           help="JSON payload path or `-` for stdin (default)")
    _add_common(sub_apply)
    _add_instance(sub_apply)

    sub_lc = subparsers.add_parser(
        "label-check",
        help="compare an HFDL channel's UTC label with hf-timestd's",
    )
    sub_lc.add_argument("--radiod-id", default=None,
                        help="ID of the [[radiod]] block to use")
    sub_lc.add_argument("--ref-freq-hz", type=float, required=True,
                        help="frequency of the hf-timestd reference channel")
    sub_lc.add_argument("--ref-ssrc", type=int, default=None,
                        help="pick the reference channel by SSRC if several "
                             "iq channels share the frequency")
    sub_lc.add_argument("--band", required=True,
                        help="HFDL band whose sample rate the probe uses")
    sub_lc.add_argument("--seconds", type=float, default=30.0)
    sub_lc.add_argument("--repeats", type=int, default=5)
    sub_lc.add_argument("--json", action="store_true",
                        help="print one JSON object per repeat")
    sub_lc.add_argument("--out", type=Path,
                        default=Path("/var/lib/hfdl-recorder/label_check_results.toml"),
                        help="write the per-band median lag here, for the "
                             "operator; nothing reads this file (the batch "
                             "applies no correction)")
    _add_common(sub_lc)

    sub_sq = subparsers.add_parser(
        "squitter-analyze",
        help="time saved squitter windows into the local squitter_timing table",
    )
    sub_sq.add_argument("--dir", type=Path, default=None,
                        help="window directory (default: the config's "
                             "[timing_squitters] window_dir)")
    sub_sq.add_argument("--instance", default=None,
                        help="resolve the config as the daemon does "
                             "(/etc/hfdl-recorder/<instance>.toml, else the "
                             "shared config)")
    sub_sq.add_argument("--radiod-id", default=None,
                        help="analyse this radiod's windows only")
    sub_sq.add_argument("--since", default=None,
                        help="skip windows nominally before this UTC time "
                             "(ISO 8601, or Unix seconds)")
    sub_sq.add_argument("--csv", type=Path, default=None,
                        help="also write this run's rows to this CSV file")
    sub_sq.add_argument("--jsonl", type=Path, default=None,
                        help="also append the rows to this JSON-lines file")
    sub_sq.add_argument("--no-sink", action="store_true",
                        help="store rows only in --csv/--jsonl, never in "
                             "sigmond's sink (off-station use; sigmond need "
                             "not be installed)")
    sub_sq.add_argument("--registration-dir", type=Path,
                        default=Path("/var/lib/timestd/t3_shadow"),
                        help="hf-timestd T3 shadow minute rows (read only)")
    sub_sq.add_argument("--authority-db", type=Path,
                        default=Path("/var/lib/timestd/authority_history.db"),
                        help="hf-timestd authority history (read only): names "
                             "the tier and sigma that labelled a row without "
                             "a T6 anchor; missing or unreadable gives "
                             "\"unknown\"")
    sub_sq.add_argument("--max", type=int, default=2000, dest="max_windows",
                        help="analyse at most this many windows per run")
    _add_common(sub_sq)

    from hfdl_recorder.storage_expire import add_expire_verb
    add_expire_verb(subparsers)

    return parser


def _parse_since(text):
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()


def main():
    _contract_quiet = any(
        arg in ("inventory", "validate", "version", "storage")
        for arg in sys.argv[1:3]
    )

    root = logging.getLogger()
    if _contract_quiet:
        root.setLevel(logging.WARNING)
    else:
        root.setLevel(_resolve_log_level())

    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(levelname)s:%(name)s:%(message)s")
        )
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            if _contract_quiet:
                handler.setLevel(logging.WARNING)

    if not _contract_quiet:
        logging.info("hfdl-recorder starting")

    parser = build_parser()

    args = parser.parse_args()

    if getattr(args, "log_level", None) and not _contract_quiet:
        level_name = args.log_level.upper()
        if hasattr(logging, level_name):
            root.setLevel(getattr(logging, level_name))

    if args.command == "inventory":
        _handle_inventory(args)
    elif args.command == "validate":
        _handle_validate(args)
    elif args.command == "version":
        _handle_version(args)
    elif args.command == "daemon":
        try:
            _handle_daemon(args)
        except Exception:
            # A crash must not look like a clean stop to systemd.
            logging.getLogger("hfdl_recorder.daemon").exception(
                "hfdl-recorder daemon exited on a fatal error")
            sys.exit(1)
    elif args.command == "status":
        _handle_status(args)
    elif args.command == "config":
        _handle_config(args)
    elif args.command == "label-check":
        from hfdl_recorder.timing.label_check import run_label_check
        sys.exit(run_label_check(args))
    elif args.command == "squitter-analyze":
        sys.exit(_handle_squitter_analyze(args, parser))
    elif args.command == "storage":
        func = getattr(args, "func", None)
        if func is None:
            parser.parse_args(["storage", "--help"])
        sys.exit(func(args))
    else:
        parser.print_help()
        sys.exit(1)


def _squitter_dir(args) -> Path:
    """--dir, else [timing_squitters] window_dir from the config the daemon
    reads, else the built-in default when no config exists (off-station)."""
    if args.dir is not None:
        return args.dir
    from hfdl_recorder.config import DEFAULTS, load_config, resolve_config_path
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        path = resolve_config_path(instance=_unescape(args.instance),
                                   explicit_path=args.config)
    try:
        return Path(load_config(path)["timing_squitters"]["window_dir"])
    except FileNotFoundError:
        default = DEFAULTS["timing_squitters"]["window_dir"]
        logging.warning("no config at %s; window dir defaults to %s", path, default)
        return Path(default)


def _squitter_reporter_id(args) -> Optional[str]:
    """The instance's [instance] reporter_id; None leaves the sigmondb rows'
    reporter empty, and wd30 takes the tar's site."""
    from hfdl_recorder.config import extract_reporter_id, resolve_config_path
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        path = resolve_config_path(instance=_unescape(args.instance),
                                   explicit_path=args.config)
    return extract_reporter_id(path)


def _handle_squitter_analyze(args, parser) -> int:
    from hfdl_recorder.timing import batch
    if args.no_sink and not (args.csv or args.jsonl):
        parser.error("--no-sink needs --csv or --jsonl")
    counts = batch.run_batch(
        _squitter_dir(args), registration_dir=args.registration_dir,
        since=_parse_since(args.since), radiod_id=_squitter_radiod_id(args),
        max_windows=args.max_windows, csv_path=args.csv, jsonl_path=args.jsonl,
        sink=not args.no_sink, reporter_id=_squitter_reporter_id(args),
        authority_db=args.authority_db)
    return 1 if counts.get("stopped") else 0


def _handle_config(args):
    from hfdl_recorder import configurator

    sub = getattr(args, "config_command", None)
    if sub == "init":
        sys.exit(configurator.cmd_config_init(args))
    if sub == "edit":
        sys.exit(configurator.cmd_config_edit(args))
    if sub == "show":
        sys.exit(configurator.cmd_config_show(args))
    if sub == "apply":
        sys.exit(configurator.cmd_config_apply(args))
    print("usage: hfdl-recorder config {init|edit|show|apply}")
    sys.exit(2)


def _resolved_config_path(args) -> Path:
    """--config, else $HFDL_RECORDER_CONFIG, else the --instance file, else
    the legacy shared config.  An --instance names that receiver's file
    only: no fallback to the shared config."""
    from hfdl_recorder.config import DEFAULT_CONFIG_PATH, per_instance_config_path
    if getattr(args, "config", None):
        return args.config
    env = os.environ.get("HFDL_RECORDER_CONFIG")
    if env:
        return Path(env)
    instance = getattr(args, "instance", None)
    if instance:
        return per_instance_config_path(instance)
    return DEFAULT_CONFIG_PATH


def _contract_config_paths(args) -> list:
    """The configs inventory and validate report on: the one the caller
    names, or the shared config when it exists; on a station migrated to
    per-receiver instances (no shared config), every per-instance file."""
    from hfdl_recorder.config import per_instance_config_paths
    path = _resolved_config_path(args)
    named = (getattr(args, "config", None) or getattr(args, "instance", None)
             or os.environ.get("HFDL_RECORDER_CONFIG"))
    if named or path.exists():
        return [path]
    return per_instance_config_paths() or [path]


def _merge_payloads(payloads: list) -> dict:
    """One payload from one per config.  The first carries the header;
    instances, issues and log paths add up; config_paths lists them all."""
    if len(payloads) == 1:
        return payloads[0]
    out = dict(payloads[0])
    out["config_paths"] = [p["config_path"] for p in payloads]
    for key in ("instances", "issues"):
        out[key] = [item for p in payloads for item in p.get(key, [])]
    if any("log_paths" in p for p in payloads):
        out["log_paths"] = {k: v for p in payloads
                            for k, v in p.get("log_paths", {}).items()}
    if any("ok" in p for p in payloads):
        out["ok"] = all(p.get("ok", True) for p in payloads)
    return out


def _handle_inventory(args):
    from hfdl_recorder.config import load_config
    from hfdl_recorder.contract import build_inventory

    payloads = []
    for config_path in _contract_config_paths(args):
        try:
            config = load_config(config_path)
        except FileNotFoundError:
            payloads.append({
                "client": "hfdl-recorder",
                "version": "0.1.0",
                "contract_version": "0.8",
                "config_path": str(config_path),
                "instances": [],
                "issues": [
                    {
                        "severity": "fail",
                        "instance": "all",
                        "message": f"config not found: {config_path}",
                    }
                ],
            })
            continue
        payloads.append(build_inventory(config, config_path))
    print(json.dumps(_merge_payloads(payloads), indent=2))


def _handle_validate(args):
    from hfdl_recorder.config import load_config
    from hfdl_recorder.contract import build_validate

    payloads = []
    for config_path in _contract_config_paths(args):
        try:
            config = load_config(config_path)
        except FileNotFoundError:
            payloads.append({
                "ok": False,
                "config_path": str(config_path),
                "issues": [
                    {
                        "severity": "fail",
                        "instance": "all",
                        "message": f"config not found: {config_path}",
                    }
                ],
            })
            continue
        payloads.append(build_validate(config, config_path))
    payload = _merge_payloads(payloads)
    print(json.dumps(payload, indent=2))
    if not payload["ok"]:
        sys.exit(1)


def _handle_version(args):
    from hfdl_recorder import __version__
    from hfdl_recorder.version import GIT_INFO

    payload = {
        "client": "hfdl-recorder",
        "version": __version__,
    }
    if GIT_INFO:
        payload["git"] = GIT_INFO
    print(json.dumps(payload, indent=2))


def _handle_daemon(args):
    _install_sighup_handler()
    logger = logging.getLogger("hfdl_recorder.daemon")

    from hfdl_recorder.config import (
        extract_reporter_id, load_config, resolve_config_path,
    )
    from hfdl_recorder.core.daemon import HfdlRecorder

    # Per-instance config first (sigmond MULTI-INSTANCE-ARCHITECTURE.md §4):
    # /etc/hfdl-recorder/<instance>.toml when it exists, else the legacy
    # shared config with a DeprecationWarning.
    instance = _unescape(getattr(args, "instance", None))
    config_path = resolve_config_path(
        instance=instance, explicit_path=args.config,
    )
    config = load_config(config_path)
    # The receiver's reporter id from the [instance] block; None for a
    # legacy shared config (its squitter rows keep an empty reporter).
    reporter_id = extract_reporter_id(config)
    radiod_block = _instance_block(config, config_path,
                                   _unescape(args.radiod_id), instance,
                                   reporter_id)

    logger.info(
        "Starting hfdl-recorder daemon for radiod %s "
        "(config=%s, reporter_id=%s)",
        radiod_block.get("status", "<unconfigured>"), config_path,
        reporter_id or "<none: legacy shared config>",
    )

    recorder = HfdlRecorder(config, radiod_block, reporter_id=reporter_id)
    recorder.run()


def _unescape(name):
    """%i keeps systemd's spelling (AC0G\\x3dB1A); read it as the name."""
    if not name:
        return name
    from hfdl_recorder._reporter_id import unescape_systemd_instance
    return unescape_systemd_instance(name)


def _instance_block(config, config_path, radiod_id, instance, reporter_id):
    """The [[radiod]] block this instance records.

    A per-receiver config (its [instance] block names a reporter) holds that
    receiver's one radiod block; the unit's --radiod-id %i carries the
    reporter key (AC0G-B1A), not a radiod, and selects nothing.  The block
    comes from the file, never synthesized from /etc/radio: a radiod named
    like the key must not replace the file's bands.  A legacy shared config
    keeps strict matching on --radiod-id (hfdl-recorder@<radiod>)."""
    from hfdl_recorder.config import resolve_radiod_block
    if reporter_id:
        blocks = config.get("radiod", [])
        if isinstance(blocks, dict):
            blocks = [blocks]
        named = [b for b in blocks if b.get("status") == radiod_id]
        if named:
            return named[0]
        if len(blocks) == 1:
            return blocks[0]
        raise ValueError(
            f"{config_path} names reporter {reporter_id} but holds "
            f"{len(blocks)} [[radiod]] blocks; a receiver has one radiod")
    try:
        return resolve_radiod_block(config, radiod_id)
    except ValueError:
        # A per-instance file without an [instance] block, started by a
        # reporter-keyed unit: take its one block.  A legacy shared config
        # started without --instance keeps strict matching.
        if radiod_id is None or instance is None:
            raise
        logging.getLogger("hfdl_recorder.daemon").warning(
            "--radiod-id=%r did not resolve in %s (--instance=%r); using "
            "its single block.  Give the file an [instance] reporter_id.",
            radiod_id, config_path, instance,
        )
        return resolve_radiod_block(config, None)


def _squitter_radiod_id(args) -> Optional[str]:
    """The radiod whose windows to analyse: the window keeper files them
    under the radiod's status name.  For a per-receiver config that is its
    block's status (the unit's --radiod-id %i is the reporter key, which
    names no window directory); otherwise --radiod-id as given."""
    from hfdl_recorder.config import (
        extract_reporter_id, load_config, resolve_config_path,
        resolve_radiod_status,
    )
    import warnings
    radiod_id = _unescape(args.radiod_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        path = resolve_config_path(instance=_unescape(args.instance),
                                   explicit_path=args.config)
    try:
        config = load_config(path)
    except FileNotFoundError:
        return radiod_id
    reporter_id = extract_reporter_id(config)
    if not reporter_id:
        return radiod_id
    try:
        block = _instance_block(config, path, radiod_id, args.instance,
                                reporter_id)
        return resolve_radiod_status(block)
    except ValueError as exc:
        # No single radiod in the file: analyse as asked, and say why.
        logging.warning("squitter-analyze: %s; using --radiod-id %r",
                        exc, radiod_id)
        return radiod_id


def _handle_status(args):
    print("hfdl-recorder: not running (Phase 1 not yet implemented)")
    sys.exit(2)


if __name__ == "__main__":
    main()
