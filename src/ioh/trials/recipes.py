"""Recipe loading and trigger matching. Recipes live in <harness root>/recipes."""
import operator
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
RECIPE_DIR = Path(__file__).resolve().parents[3] / "recipes"   # independent of the CWD


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Signal(Strict):
    metric: str
    condition: str


class Lever(Strict):
    lever: str
    values: list[Any] = []
    with_flags: dict[str, Any] = {}


class Recipe(Strict):
    name: str
    version: float
    kind: Literal["server_flags", "manual"] = "server_flags"
    diagnosis: str
    signals: list[Signal] = []          # ANY one firing is enough
    trials: list[Lever] = []
    changes_model: bool = False
    notes: str = ""


def load_recipe(name: str, folder: Path = RECIPE_DIR) -> Recipe:
    return Recipe.model_validate(yaml.safe_load((folder / f"{name}.yaml").read_text()))


def matched(recipe: Recipe, observed: dict) -> list[str]:
    hits = []
    for s in recipe.signals:
        op, threshold = s.condition.split()
        value = observed.get(s.metric)
        if value is not None and OPS[op](value, float(threshold)):
            hits.append(f"{s.metric}={value:.3g} {s.condition}")
    return hits
