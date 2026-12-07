from datetime import datetime
from pathlib import Path


def create_run_dir(base_dir="experiments/training"):
    """Makes and returns a new folder <base_dir>/<mm.dd.yy>/run<N>/."""
    date_dir = Path(base_dir) / datetime.now().strftime("%m.%d.%y")
    date_dir.mkdir(parents=True, exist_ok=True)

    # next free run number for today
    existing = [int(p.name[3:]) for p in date_dir.iterdir()
                if p.is_dir() and p.name.startswith("run") and p.name[3:].isdigit()]
    run_dir = date_dir / f"run{max(existing, default=0) + 1}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
