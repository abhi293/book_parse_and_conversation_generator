"""Deterministic, append-only inference-ledger utilities for generated annotations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _id(*parts: str) -> str:
    raw = "|".join(str(x) for x in parts)
    return "inf_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def ledger_rows(record_id: str, session_number: int, annotations: list[dict],
                previous: list[dict] | None = None) -> list[dict]:
    """Convert model hypotheses to durable revisions; hypotheses remain unverified."""
    previous = previous or []
    latest = {}
    for row in previous:
        latest[(row.get("participant_id"), row.get("subject"), row.get("claim"))] = row
    output = []
    for ann in annotations:
        pid = ann.get("participant_id") or "participant_unknown"
        turn_id = ann.get("turn_id", "turn_unknown")
        facts = ann.get("known_facts", [])
        for hypothesis in ann.get("hypotheses", []):
            if isinstance(hypothesis, str):
                claim, subject, evidence, confidence, uncertainty = hypothesis, "client_state", [], ann.get("confidence", 0.5), "Model-generated hypothesis; requires review."
            elif isinstance(hypothesis, dict):
                claim = hypothesis.get("claim") or hypothesis.get("interpretation") or hypothesis.get("text")
                if not claim:
                    continue
                subject = hypothesis.get("subject", "client_state")
                evidence = hypothesis.get("supporting_evidence", ann.get("supporting_evidence", [turn_id]))
                confidence = hypothesis.get("confidence", ann.get("confidence", 0.5))
                uncertainty = hypothesis.get("uncertainty", ann.get("uncertainty", ""))
            else:
                continue
            key = (pid, subject, claim)
            prior = latest.get(key)
            history = list(prior.get("revision_history", [])) if prior else []
            history.append({"session_number": session_number, "turn_id": turn_id,
                            "status": "unverified", "confidence": confidence})
            row = {
                "schema_version": "2.0.0", "inference_id": prior.get("inference_id") if prior else _id(record_id, pid, subject, claim),
                "record_id": record_id, "participant_id": pid, "subject": subject,
                "inference_type": "hypothesis", "claim": claim,
                "evidence_refs": list(dict.fromkeys(evidence or [turn_id])),
                "contradictions": ann.get("contradictions", []), "confidence": confidence,
                "uncertainty": uncertainty, "status": "unverified",
                "first_observed_session": prior.get("first_observed_session", session_number) if prior else session_number,
                "last_updated_session": session_number, "revision_history": history,
                "explicit_facts_context": facts,
            }
            output.append(row)
            latest[key] = row
    return output


def read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def participant_state_rows(record_id: str, session_number: int, updates: list[dict],
                           previous: list[dict] | None = None) -> list[dict]:
    """Create append-only participant state revisions from explicitly labelled updates."""
    previous = previous or []
    latest = {}
    for item in previous:
        latest[item.get("participant_id")] = item
    rows = []
    for update in updates:
        participant_id = update.get("participant_id")
        if not participant_id:
            continue
        prior = latest.get(participant_id)
        revisions = list(prior.get("revision_history", [])) if prior else []
        revisions.append({"session_number": session_number,
                          "beliefs": update.get("beliefs", []),
                          "emotional_state": update.get("emotional_state", ""),
                          "knowledge_changes": update.get("knowledge_changes", []),
                          "evidence_refs": update.get("evidence_refs", [])})
        row = {
            "schema_version": "2.0.0",
            "state_id": prior.get("state_id") if prior else _id(record_id, participant_id, "state"),
            "record_id": record_id, "participant_id": participant_id,
            "session_number": session_number,
            "beliefs": update.get("beliefs", []),
            "emotional_state": update.get("emotional_state", ""),
            "behavioral_intentions": update.get("behavioral_intentions", []),
            "knowledge_changes": update.get("knowledge_changes", []),
            "evidence_refs": update.get("evidence_refs", []),
            "contradictions": update.get("contradictions", []),
            "uncertainty": update.get("uncertainty", ""),
            "revision_history": revisions,
        }
        rows.append(row)
        latest[participant_id] = row
    return rows
