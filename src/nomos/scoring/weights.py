"""Pesos de la jerarquía AHP. Los valores por defecto conservan el prototipo previo."""

import json
import math
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nomos.scoring.rubrics import RUBRIC


def validate_weights(weights: Sequence[float]) -> None:
    if not weights or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Los pesos deben ser finitos y no negativos")
    if abs(sum(weights) - 1) > 1e-6:
        raise ValueError("Los pesos deben sumar 1")


def _equal(signal: str) -> dict[str, float]:
    criteria = RUBRIC[signal]["criterios"]
    return {c["id"]: 1 / len(criteria) for c in criteria}


class HierarchicalWeights(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    signals: tuple[float, float, float] = (1/3, 1/3, 1/3)
    s1_components: tuple[float, float] = (0.8, 0.2)  # pruebas, calidad (modula tasa)
    quality: dict[str, float] = Field(default_factory=lambda: _equal("S1"))
    s2: dict[str, float] = Field(default_factory=lambda: _equal("S2"))
    s3: dict[str, float] = Field(default_factory=lambda: _equal("S3"))

    @model_validator(mode="after")
    def check_weights(self) -> "HierarchicalWeights":
        validate_weights(self.signals)
        if self.signals[0] + self.signals[2] == 0:
            raise ValueError("P común indefinido: w1 + w3 = 0 (P1.26)")
        validate_weights(self.s1_components)
        for signal, weights in [("S1", self.quality), ("S2", self.s2), ("S3", self.s3)]:
            if set(weights) != set(_equal(signal)):
                raise ValueError(f"Pesos de {signal}: deben cubrir exactamente los criterios de la rúbrica")
            validate_weights(list(weights.values()))
        return self


def load_weights(path: Path) -> HierarchicalWeights:
    """Lee un objeto de pesos o el reporte completo de experiments/juicio_expertos.py."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("Se esperaba un objeto de pesos")
    if data.get("aplicable") is False:
        raise ValueError("El panel contiene juicios inconsistentes; revisar antes de aplicar")
    return HierarchicalWeights.model_validate(data.get("pesos", data))
