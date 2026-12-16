"""A timer that starts late after boot must still fire.

systemd treats an OnBootSec= that lies in the past when the timer starts as
spent, and OnUnitActiveSec= or OnUnitInactiveSec= count only from the
service's last run.  A timer with only those never fires when it starts more
than OnBootSec after boot and its service has not run since: AB4EJ,
2026-11-18, whose archiver stopped for five hours while its disk filled.
OnActiveSec= counts from the timer's own start, so it arms the first run
whenever the timer starts.
"""

from pathlib import Path

SYSTEMD = Path(__file__).resolve().parent.parent / "systemd"
REPEATS = {"OnUnitActiveSec", "OnUnitInactiveSec"}


def _timer_keys(path: Path) -> set[str]:
    keys = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if "=" in line and not line.startswith(("#", ";", "[")):
            keys.add(line.split("=", 1)[0].strip())
    return keys


def test_every_relative_timer_arms_on_its_own_start():
    timers = sorted(SYSTEMD.glob("*.timer"))
    assert timers
    stuck = [t.name for t in timers
             if REPEATS & (k := _timer_keys(t))
             and not {"OnCalendar", "OnActiveSec"} & k]
    assert stuck == []
