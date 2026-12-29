"""Samples nvidia-smi on THIS machine. Only meaningful when the server is local."""
import csv
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .inventory import smi
from .power_monitor import EnergyMeter

FIELDS = "index,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm"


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
