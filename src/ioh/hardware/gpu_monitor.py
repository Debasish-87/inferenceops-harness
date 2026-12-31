"""Samples nvidia-smi on THIS machine. Only meaningful when the server is local."""
import csv
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .inventory import smi
from .power_monitor import EnergyMeter

FIELDS = "index,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,memory.total"


class GpuMonitor:
    def __init__(self, path: Path, interval: float = 1.0):
        self.path, self.interval = Path(path), interval
        self.meter, self._stop = EnergyMeter(), threading.Event()

    def _run(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        last = time.monotonic()
        with self.path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ts"] + FIELDS.split(","))
            while not self._stop.wait(self.interval):
                rows, t = smi(FIELDS), time.monotonic()
                for r in rows:
                    w.writerow([datetime.now(timezone.utc).isoformat()] + r)
                    if len(r) > 3:
                        self.meter.add(r[3], t - last)
                last = t

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=15)

    @property
    def energy(self):
        return self.meter.energy

    def stats(self) -> dict:
        return gpu_stats(self.path)


COLUMNS = {"utilization_pct": "utilization.gpu", "memory_used_mb": "memory.used",
           "power_watts": "power.draw", "temperature_c": "temperature.gpu"}


def gpu_stats(path: Path) -> dict:
    """avg/max across every sample of every GPU, and per GPU. Missing values are None."""
    rows = list(csv.DictReader(Path(path).open())) if Path(path).exists() else []

    def numbers(items, column):
        out = []
        for r in items:
            try:
                out.append(float(r[column]))
            except (KeyError, TypeError, ValueError):
                pass
        return out

    def stat(items):
        d = {}
        for name, column in COLUMNS.items():
            v = numbers(items, column)
            d[f"{name}_avg"] = sum(v) / len(v) if v else None
            d[f"{name}_max"] = max(v) if v else None
        used, total = numbers(items, "memory.used"), numbers(items, "memory.total")
        d["memory_utilization_pct"] = 100 * sum(used) / sum(total) if total and sum(total) else None
        return d

    out = stat(rows)
    out["per_gpu"] = {i: stat([r for r in rows if r["index"] == i])
                      for i in sorted({r.get("index") for r in rows if r.get("index") is not None})}
    return out
