class EnergyMeter:
    """Integrates power samples (watts) into watt-hours. None until something was measured."""

    def __init__(self):
        self.wh, self.samples = 0.0, 0

    def add(self, watts: str, seconds: float):
        try:
            self.wh += float(watts) * seconds / 3600
            self.samples += 1
        except ValueError:
            pass

    @property
    def energy(self):
        return self.wh if self.samples else None
