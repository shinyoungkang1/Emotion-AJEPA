from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ONTOLOGY_PATH = Path(__file__).resolve().parents[2] / "ontology" / "emotion_ontology.json"


def load_ontology(path: str | Path = ONTOLOGY_PATH) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
