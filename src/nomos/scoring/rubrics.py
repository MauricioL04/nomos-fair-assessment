"""Criterios y anclas generales de la única rúbrica del prototipo."""

import json

from nomos.config import EXERCISES_DIR

RUBRIC_PATH = EXERCISES_DIR.parent / "rubrics" / "rubricas_v1.json"
RUBRIC = json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))["senales"]


def rubric_anchors(signal: str) -> dict[str, dict[int, str]]:
    return {
        c["id"]: {int(n): text for n, text in c["anclas"].items()}
        for c in RUBRIC[signal]["criterios"]
    }
