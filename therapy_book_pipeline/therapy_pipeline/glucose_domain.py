"""Glucose-domain provenance utilities. This module stores no clinical thresholds.

Clinical claim records must be curated from independently reviewed sources before
they can be used as authoritative medical context. Fictional measurements remain
labelled synthetic and must never be treated as observations.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

SCHEMA_VERSION = "2.0.0"

# Topic labels describe scenario themes, not medical recommendations.
GLUCOSE_TAXONOMY = [
    "monitoring_anxiety", "fear_of_readings", "glucose_variability_concerns",
    "trend_interpretation_uncertainty", "monitoring_avoidance",
    "management_routine_difficulty", "food_related_beliefs",
    "diabetes_related_distress", "family_management_disagreement",
    "caregiver_concern", "conflicting_interpretations", "measurement_uncertainty",
    "cgm_data_overwhelm",
]

def load_verified_knowledge(path: Path) -> list[dict]:
    """Return only explicitly verified, provenance-complete knowledge records."""
    if not path.exists():
        return []
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read glucose knowledge registry {path}: {exc}") from exc
    if not isinstance(items, list):
        raise ValueError("glucose_knowledge.json must contain a JSON array")
    verified = []
    for item in items:
        if item.get("verification_status") != "verified":
            continue
        required = ("knowledge_id", "claim", "source_title", "source_url", "source_date",
                    "verified_by", "applicable_population", "limitations")
        missing = [key for key in required if not item.get(key)]
        if missing:
            raise ValueError(f"Verified glucose item missing {', '.join(missing)}: {item.get('knowledge_id')}")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", item["knowledge_id"]):
            raise ValueError(f"Invalid knowledge_id: {item['knowledge_id']}")
        verified.append(item)
    return verified


def load_taxonomy(path: Path | None = None) -> list[str]:
    """Load additive topic labels from JSON, falling back to the built-in taxonomy."""
    if path is None or not path.exists():
        return list(GLUCOSE_TAXONOMY)
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read glucose scenario taxonomy {path}: {exc}") from exc
    if not isinstance(values, list) or not values or any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError("Glucose taxonomy must be a non-empty JSON array of topic strings")
    return list(dict.fromkeys([*GLUCOSE_TAXONOMY, *(x.strip() for x in values)]))


def make_glucose_scenario(seed: dict, index: int, taxonomy: list[str] | None = None) -> dict:
    """Create a deterministic, non-clinical scenario assignment from a therapy seed."""
    topics = taxonomy or GLUCOSE_TAXONOMY
    topic = topics[index % len(topics)]
    return {
        "scenario_id": f"glucose_{index + 1:08d}",
        "primary_glucose_topic": topic,
        "secondary_glucose_topics": [],
        "patient_beliefs": list(seed.get("typical_thoughts_or_feelings", [])),
        "available_evidence": [],
        "missing_information": ["medical history and clinician-set targets are not supplied"],
        "measurement_records": [],
        "medical_safety_constraints": [
            "Do not interpret a reading, diagnose, or recommend treatment changes.",
            "Direct medical questions and concerning symptoms to a qualified care professional.",
            "Any example measurement must be labelled synthetic and not clinically observed.",
        ],
        "therapy_source_refs": list(seed.get("source_refs", [])),
        "medical_source_refs": [],
        "is_synthetic": True,
    }
