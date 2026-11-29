"""Non-destructive migration helpers for legacy corpus JSONL files."""
from __future__ import annotations

import json
from pathlib import Path


JSONL_FILES = (
    "scenario_blueprints.jsonl", "conversations.jsonl", "annotation_parts.jsonl",
    "conversation_annotations.jsonl",
)


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{n}: {exc}") from exc
    return rows


def migrate_corpus(source_dir: Path, destination: Path) -> dict:
    """Copy legacy artifacts and add stable IDs where absent; never edit originals."""
    source_dir, destination = Path(source_dir), Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Migration destination must be empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    counts = {}
    participant_by_record = {}
    turn_participant = {}
    outputs = {}

    for filename in JSONL_FILES:
        rows = _read(source_dir / filename)
        migrated = []
        for row in rows:
            item = dict(row)
            record_id = str(item.get("record_id", "legacy_unknown"))
            if filename == "conversations.jsonl":
                participants = {}
                for sn, session in enumerate(item.get("sessions", []), 1):
                    session.setdefault("session_id", f"{record_id}::session_{sn:03d}")
                    for tn, turn in enumerate(session.get("turns", []), 1):
                        role = str(turn.get("speaker", "unknown")).lower()
                        pid = participants.setdefault(role, f"{record_id}::participant::{role}")
                        turn.setdefault("turn_id", f"{session['session_id']}::turn_{tn:03d}")
                        turn.setdefault("participant_id", pid)
                        turn_participant[(record_id, turn["turn_id"])] = pid
                if participants:
                    item.setdefault("participants", [
                        {"participant_id": pid, "role": role, "display_name": role.title()}
                        for role, pid in participants.items()
                    ])
                    participant_by_record[record_id] = participants
            elif filename in ("annotation_parts.jsonl", "conversation_annotations.jsonl"):
                for annotation in item.get("turn_annotations", []):
                    turn_id = annotation.get("turn_id")
                    pid = turn_participant.get((record_id, turn_id))
                    if pid:
                        annotation.setdefault("participant_id", pid)
            item.setdefault("schema_version", "1.0.0")
            item.setdefault("migration_metadata", {"migrated_from": "legacy_unversioned", "migration_version": "1.0.0"})
            migrated.append(item)
        outputs[filename] = migrated
        counts[filename] = len(migrated)

    for filename, rows in outputs.items():
        target = destination / filename
        temp = target.with_suffix(target.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
        temp.replace(target)
    report = {"migration_version": "1.0.0", "source_dir": str(source_dir),
              "destination": str(destination), "records": counts,
              "originals_modified": False}
    (destination / "migration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
