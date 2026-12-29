from . import comparison, executive, technical
from .common import optional


def build(store, cfg) -> str:
    base = store.read("baseline/summary.json")
    trials = optional(store, "trials/results.json")
    store.seal()
    store.text("reports/comparison.md", comparison.render(store, cfg, base, trials))
    text = executive.render(store, cfg, base, trials)
    store.text("reports/executive.md", text)
    store.text("reports/technical.md", technical.render(store, cfg, base, trials))
    return text
