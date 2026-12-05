"""Checkpointed bilingual synthetic counselling corpus generation.

Providers:
  Gemini, Ollama, OpenAI, OpenRouter, NVIDIA NIM, Hugging Face,
  Groq, Together, Fireworks, DeepSeek, Mistral, Cerebras, xAI,
  and arbitrary OpenAI-compatible endpoints.

Run behaviour:
  CORPUS_RUN_MODE=resume (default):
      Continue the corpus in OUTPUT_DIR. --count is the TOTAL target.
      Example: an existing 100-record corpus + --count 250 generates 101..250.
  CORPUS_RUN_MODE=new:
      Create an isolated run under OUTPUT_DIR/corpus_runs/<run-id>/.
      Existing corpus files are not modified.

Each stage is checkpointed independently in JSONL and fsynced:
  scenario_blueprints.jsonl
  conversations.jsonl
  annotation_parts.jsonl       (one checkpoint per session)
  conversation_annotations.jsonl (merged final annotations)

A rerun skips completed stages and completed annotation sessions. Invalid model
JSON is retried with a repair instruction; failed raw responses are preserved
under corpus_failures/. Provider cooldowns are persisted per run directory.

Records run sequentially by default. CORPUS_MAX_CONCURRENCY enables bounded
record-level threads; stage calls within one record remain ordered so session
annotations can use the participant state from earlier sessions.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


class ProviderCooldownError(RuntimeError):
    """Provider/model is in a persisted cooldown; rerun after retry_at."""


class ProviderConfigurationError(RuntimeError):
    """Provider configuration is missing or invalid."""


class ProviderQuotaExhaustedError(RuntimeError):
    """A non-retryable billing/usage quota has been exhausted."""


class ModelJSONError(RuntimeError):
    """A model returned content that could not be parsed as one JSON object."""

    def __init__(self, message: str, raw: str = "", category: str = "invalid_json"):
        super().__init__(message)
        self.raw = raw
        self.category = category


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except ImportError:
        pass


def _setting(cfg: dict, key: str, env_name: str | None = None,
             default: Any = None, env_first: bool = False) -> Any:
    env_value = os.getenv(env_name or key.upper())
    cfg_value = cfg.get(key) if isinstance(cfg, dict) else None
    value = (env_value if env_value not in (None, "") else cfg_value) if env_first else (
        cfg_value if cfg_value not in (None, "") else env_value
    )
    return default if value in (None, "") else value


def _bool_setting(cfg: dict, key: str, env_name: str, default: bool) -> bool:
    value = str(_setting(cfg, key, env_name, str(default).lower())).strip().lower()
    return value in ("1", "true", "yes", "on")


def _int_setting(cfg: dict, key: str, env_name: str | None = None,
                 default: int = 0, minimum: int = 0) -> int:
    try:
        return max(minimum, int(_setting(cfg, key, env_name, default)))
    except (TypeError, ValueError):
        return default


def _float_setting(cfg: dict, key: str, env_name: str | None = None,
                   default: float = 0.0, minimum: float = 0.0) -> float:
    try:
        return max(minimum, float(_setting(cfg, key, env_name, default)))
    except (TypeError, ValueError):
        return default


_OPENAI_COMPATIBLE = {
    "openai": {
        "key": "OPENAI_API_KEY", "model": "OPENAI_MODEL", "base": None,
        "cfg_key": "openai_api_key", "model_cfg": "openai_model",
    },
    "openrouter": {
        "key": "OPENROUTER_API_KEY", "model": "OPENROUTER_MODEL",
        "base": "https://openrouter.ai/api/v1",
        "cfg_key": "openrouter_api_key", "model_cfg": "openrouter_model",
        "base_env": "OPENROUTER_BASE_URL", "base_cfg": "openrouter_base_url",
    },
    "nvidia": {
        "key": "NVIDIA_API_KEY", "model": "NVIDIA_MODEL",
        "base": "https://integrate.api.nvidia.com/v1",
        "cfg_key": "nvidia_api_key", "model_cfg": "nvidia_model",
        "base_env": "NVIDIA_BASE_URL", "base_cfg": "nvidia_base_url",
    },
    "huggingface": {
        "key": "HUGGINGFACE_API_KEY", "model": "HUGGINGFACE_MODEL",
        "base": "https://router.huggingface.co/v1",
        "cfg_key": "huggingface_api_key", "model_cfg": "huggingface_model",
        "base_env": "HUGGINGFACE_BASE_URL", "base_cfg": "huggingface_base_url",
    },
    "groq": {
        "key": "GROQ_API_KEY", "model": "GROQ_MODEL",
        "base": "https://api.groq.com/openai/v1",
        "cfg_key": "groq_api_key", "model_cfg": "groq_model",
        "base_env": "GROQ_BASE_URL", "base_cfg": "groq_base_url",
    },
    "together": {
        "key": "TOGETHER_API_KEY", "model": "TOGETHER_MODEL",
        "base": "https://api.together.xyz/v1",
        "cfg_key": "together_api_key", "model_cfg": "together_model",
        "base_env": "TOGETHER_BASE_URL", "base_cfg": "together_base_url",
    },
    "fireworks": {
        "key": "FIREWORKS_API_KEY", "model": "FIREWORKS_MODEL",
        "base": "https://api.fireworks.ai/inference/v1",
        "cfg_key": "fireworks_api_key", "model_cfg": "fireworks_model",
        "base_env": "FIREWORKS_BASE_URL", "base_cfg": "fireworks_base_url",
    },
    "deepseek": {
        "key": "DEEPSEEK_API_KEY", "model": "DEEPSEEK_MODEL",
        "base": "https://api.deepseek.com/v1",
        "cfg_key": "deepseek_api_key", "model_cfg": "deepseek_model",
        "base_env": "DEEPSEEK_BASE_URL", "base_cfg": "deepseek_base_url",
    },
    "mistral": {
        "key": "MISTRAL_API_KEY", "model": "MISTRAL_MODEL",
        "base": "https://api.mistral.ai/v1",
        "cfg_key": "mistral_api_key", "model_cfg": "mistral_model",
        "base_env": "MISTRAL_BASE_URL", "base_cfg": "mistral_base_url",
    },
    "cerebras": {
        "key": "CEREBRAS_API_KEY", "model": "CEREBRAS_MODEL",
        "base": "https://api.cerebras.ai/v1",
        "cfg_key": "cerebras_api_key", "model_cfg": "cerebras_model",
        "base_env": "CEREBRAS_BASE_URL", "base_cfg": "cerebras_base_url",
    },
    "xai": {
        "key": "XAI_API_KEY", "model": "XAI_MODEL",
        "base": "https://api.x.ai/v1",
        "cfg_key": "xai_api_key", "model_cfg": "xai_model",
        "base_env": "XAI_BASE_URL", "base_cfg": "xai_base_url",
    },
    "custom": {
        "key": "LLM_API_KEY", "model": "LLM_MODEL", "base": None,
        "cfg_key": "llm_api_key", "model_cfg": "llm_model",
        "base_env": "LLM_BASE_URL", "base_cfg": "llm_base_url",
    },
}


def _provider_and_model(cfg: dict) -> tuple[str, str]:
    provider = str(_setting(cfg, "provider", "LLM_PROVIDER", "gemini", True)).strip().lower()
    provider = {"hf": "huggingface", "hugging_face": "huggingface",
                "nvidia_nim": "nvidia"}.get(provider, provider)
    if provider == "gemini":
        model = _setting(cfg, "gemini_model", "GEMINI_MODEL", "")
    elif provider == "ollama":
        model = _setting(cfg, "ollama_model", "OLLAMA_MODEL", "")
    elif provider in _OPENAI_COMPATIBLE:
        spec = _OPENAI_COMPATIBLE[provider]
        model = _setting(cfg, spec["model_cfg"], spec["model"], "")
    else:
        raise ProviderConfigurationError(
            f"Unsupported LLM_PROVIDER={provider!r}. Supported: gemini, ollama, "
            + ", ".join(_OPENAI_COMPATIBLE)
        )
    model = str(model).strip()
    if not model:
        raise ProviderConfigurationError(f"Model is not configured for provider {provider!r}.")
    return provider, model


# ---------------------------------------------------------------------------
# JSON / JSONL persistence
# ---------------------------------------------------------------------------

def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _read_jsonl(path: Path):
    if not path.exists():
        return []
    # Recover a torn final append after a process interruption without touching
    # complete checkpoint rows. A malformed newline-terminated row still errors.
    with path.open("rb") as raw_stream:
        content = raw_stream.read()
    if content and not content.endswith(b"\n"):
        last_newline = content.rfind(b"\n")
        tail = content[last_newline + 1:]
        try:
            json.loads(tail.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            with path.open("rb+") as raw_stream:
                raw_stream.seek(last_newline + 1)
                raw_stream.truncate()
                raw_stream.flush()
                os.fsync(raw_stream.fileno())
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSONL in {path} at line {line_number}: {exc}. "
                    "Do not delete the file; inspect or restore the damaged line first."
                ) from exc
    return rows


_append_locks_guard = threading.Lock()
_append_locks: dict[str, threading.Lock] = {}


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_key = str(path.resolve())
    with _append_locks_guard:
        lock = _append_locks.setdefault(lock_key, threading.Lock())
    with lock:
        with path.open("ab+") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell():
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.seek(0, os.SEEK_END)
                    stream.write(b"\n")
            stream.seek(0, os.SEEK_END)
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A unique temporary file prevents concurrent workers from clobbering one
    # another while persisting model cooldowns or manifests.
    temp = path.with_suffix(path.suffix + f".{threading.get_ident()}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _index_rows(rows: list[dict], key: str = "record_id") -> dict:
    # Last valid checkpoint wins if a user manually restored/replayed a row.
    result = {}
    for row in rows:
        value = row.get(key)
        if value is not None:
            result[value] = row
    return result


def _has_durable_complete_record(blueprint: dict | None, conversation: dict | None,
                                 annotation: dict | None) -> bool:
    """Distinguish completed corpus data from a later bookkeeping failure."""
    return bool(blueprint and conversation and annotation and
                _valid_final_annotation(conversation, annotation))


def _balanced_seed_plan(seeds: list[dict], count: int) -> list[dict]:
    """Deterministically round-robin across available modality/source buckets."""
    buckets: dict[tuple[str, str], list[dict]] = {}
    for seed in seeds:
        refs = seed.get("source_refs", [])
        source = str(refs[0]).split(":", 1)[0] if refs else "unknown_source"
        modalities = seed.get("modality_relevance") or ["uncategorized"]
        key = (str(modalities[0]), source)
        buckets.setdefault(key, []).append(seed)
    keys = sorted(buckets)
    if not keys:
        return []
    cursors = {key: 0 for key in keys}
    planned = []
    while len(planned) < count:
        added = False
        for key in keys:
            values = buckets[key]
            if cursors[key] >= len(values):
                cursors[key] = 0
            if values:
                planned.append(values[cursors[key]])
                cursors[key] += 1
                added = True
                if len(planned) >= count:
                    break
        if not added:
            break
    return planned


def _modality_seed_plan(seeds: list[dict], count: int, languages: list[str],
                       existing_blueprints: list[dict], weights=None) -> list[dict]:
    """Allocate new records by modality and language, requiring real source seeds."""
    modalities = ("cbt_beck", "person_centered_rogers")
    pools = {modality: [] for modality in modalities}
    for seed in seeds:
        values = seed.get("modality_relevance") or []
        modality = values[0] if values else "uncategorized"
        if modality in pools and seed.get("source_refs"):
            pools[modality].append(seed)
    weights = weights or {"cbt_beck": 0.5, "person_centered_rogers": 0.5}
    weights = {m: float(weights.get(m, 0)) for m in modalities}
    if any(value < 0 for value in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("Modality allocation weights must be nonnegative and sum above zero.")
    total_weight = sum(weights.values())
    weights = {m: v / total_weight for m, v in weights.items()}
    required = [m for m, weight in weights.items() if weight > 0]
    missing = [m for m in required if not pools[m]]
    if missing:
        raise RuntimeError(
            "Cannot honor the configured modality allocation; no source-grounded scenario seeds "
            f"are available for {', '.join(missing)}. Run `python main.py extract` with "
            "MAX_CHUNKS_PER_RUN=0, then `python main.py build`, and retry. No CBT fallback was used."
        )
    if not languages:
        raise ValueError("At least one generation language is required.")
    per_language_total = {lang: sum(1 for i in range(count) if languages[i % len(languages)] == lang)
                          for lang in set(languages)}
    existing = {lang: {m: 0 for m in modalities} for lang in per_language_total}
    for row in existing_blueprints:
        lang = row.get("language")
        modality = row.get("modality")
        if lang in existing and modality in modalities:
            existing[lang][modality] += 1
    planned = {lang: {m: 0 for m in modalities} for lang in per_language_total}
    cursors = {m: 0 for m in modalities}
    result = []
    for index in range(count):
        language = languages[index % len(languages)]
        current_id = f"case_{index + 1:08d}_{'en' if language.lower().startswith('english') else 'zh'}"
        old = next((row for row in existing_blueprints if row.get("record_id") == current_id), None)
        if old and old.get("modality") in pools:
            modality = old["modality"]
        else:
            targets = {m: per_language_total[language] * weights[m] for m in modalities}
            deficits = {m: targets[m] - existing[language][m] - planned[language][m]
                        for m in modalities}
            modality = max(required, key=lambda m: (deficits[m], weights[m]))
            planned[language][modality] += 1
        bucket = pools[modality]
        result.append(bucket[cursors[modality] % len(bucket)])
        cursors[modality] += 1
    return result


def _valid_blueprint(row: dict) -> bool:
    bp = row.get("blueprint") or {}
    client = bp.get("client") or {}
    return bool(row.get("source_refs") and bp.get("title") and
        bp.get("presenting_problem") and isinstance(bp.get("beliefs"), list) and
        len(bp["beliefs"]) >= 2 and isinstance(bp.get("emotions"), list) and
        bp.get("therapy_frame") and client.get("pseudonym") and
        isinstance(client.get("age"), int) and client.get("occupation_or_role") and
        client.get("cultural_and_family_context") and
        isinstance(client.get("relevant_history"), list) and client["relevant_history"] and
        isinstance(client.get("strengths_and_supports"), list) and client["strengths_and_supports"])


def _valid_conversation(row: dict) -> bool:
    sessions = row.get("sessions") or []
    is_v2 = str(row.get("schema_version", "1")).startswith("2")
    minimum_sessions, minimum_turns = (3, 8) if is_v2 else (2, 4)
    if not (len(sessions) >= minimum_sessions and all(
        isinstance(s.get("turns"), list) and len(s["turns"]) >= minimum_turns and
        all(t.get("speaker") in ("client", "therapist", "family_member", "caregiver") and t.get("text")
            for t in s["turns"])
        for s in sessions
    )):
        return False
    return not (is_v2 and any(_has_unproven_glucose_measurement(t.get("text", ""))
                              for s in sessions for t in s.get("turns", [])))


def _upgrade_conversation_identity(row: dict, record_id: str) -> dict:
    """Add stable session/turn/participant IDs to pre-identity conversation rows."""
    upgraded = json.loads(json.dumps(row, ensure_ascii=False))
    participants = {}
    for session_number, session in enumerate(upgraded.get("sessions", []), 1):
        session_id = f"{record_id}::session_{session_number:03d}"
        session["session_id"] = session_id
        for turn_number, turn in enumerate(session.get("turns", []), 1):
            role = str(turn.get("speaker", "unknown")).strip().lower() or "unknown"
            participants.setdefault(role, f"{record_id}::participant::{role}")
            turn["turn_id"] = f"{session_id}::turn_{turn_number:03d}"
            turn["participant_id"] = participants[role]

    upgraded["participants"] = [
        {"participant_id": participant_id, "role": role, "display_name": role.title()}
        for role, participant_id in participants.items()
    ]
    if not upgraded.get("schema_version"):
        upgraded["schema_version"] = "1.0.0"
    return upgraded


def _normalize_annotation_turns(result: dict, session: dict) -> bool:
    """Map sequential local aliases (t1..tN) onto their corresponding session turns."""
    turns = session.get("turns", [])
    annotations = result.get("turn_annotations", [])
    if len(annotations) != len(turns) or not turns:
        return False
    expected = [turn.get("turn_id") for turn in turns]
    returned = [item.get("turn_id") for item in annotations]
    aliases = [
        [f"t{index}" for index in range(1, len(turns) + 1)],
        [str(index) for index in range(1, len(turns) + 1)],
        [f"turn_{index}" for index in range(1, len(turns) + 1)],
    ]
    if returned == expected:
        pairs = zip(annotations, turns)
    elif returned in aliases:
        # Some models replace long IDs with conventional local turn labels.
        # Only reconcile an exact, ordered, complete sequence; otherwise retry.
        pairs = zip(annotations, turns)
    else:
        return False
    for annotation, turn in pairs:
        annotation["turn_id"] = turn["turn_id"]
        annotation["participant_id"] = turn.get("participant_id")
    return True


def _upgrade_annotation_part_identity(old_conversation: dict,
                                     new_conversation: dict,
                                     part: dict) -> dict | None:
    """Repair a complete legacy session annotation checkpoint without an API call."""
    try:
        session_number = int(part.get("session_number", 0))
    except (TypeError, ValueError):
        return None
    index = session_number - 1
    old_sessions = old_conversation.get("sessions", [])
    new_sessions = new_conversation.get("sessions", [])
    if index < 0 or index >= len(old_sessions) or index >= len(new_sessions):
        return None
    old_turns = old_sessions[index].get("turns", [])
    new_turns = new_sessions[index].get("turns", [])
    annotations = part.get("turn_annotations", [])
    if not old_turns or len(old_turns) != len(new_turns) or len(annotations) != len(old_turns):
        return None
    old_ids = [turn.get("turn_id") for turn in old_turns]
    returned_ids = [item.get("turn_id") for item in annotations]
    local_aliases = (
        [f"t{i}" for i in range(1, len(old_turns) + 1)],
        [str(i) for i in range(1, len(old_turns) + 1)],
        [f"turn_{i}" for i in range(1, len(old_turns) + 1)],
    )
    if returned_ids != old_ids and returned_ids not in local_aliases:
        return None
    if not part.get("session_summaries"):
        return None
    expected_participants = {turn.get("participant_id") for turn in new_turns}
    state_updates = part.get("participant_state_updates", [])
    if (None in expected_participants
            or {item.get("participant_id") for item in state_updates} != expected_participants):
        return None

    upgraded = json.loads(json.dumps(part, ensure_ascii=False))
    id_map = {}
    for turn_index, (old, new) in enumerate(zip(old_turns, new_turns), 1):
        id_map[old.get("turn_id")] = new.get("turn_id")
        id_map[f"t{turn_index}"] = new.get("turn_id")
        id_map[str(turn_index)] = new.get("turn_id")
        id_map[f"turn_{turn_index}"] = new.get("turn_id")
    for annotation, new_turn in zip(upgraded["turn_annotations"], new_turns):
        annotation["turn_id"] = new_turn["turn_id"]
        annotation["participant_id"] = new_turn["participant_id"]
        for field in ("supporting_evidence", "evidence_refs"):
            if isinstance(annotation.get(field), list):
                annotation[field] = [id_map.get(value, value) for value in annotation[field]]
    for state in upgraded.get("participant_state_updates", []):
        if isinstance(state.get("evidence_refs"), list):
            state["evidence_refs"] = [id_map.get(value, value) for value in state["evidence_refs"]]
    upgraded["identity_migrated"] = True
    return upgraded


def _complete_turn_annotations(conversation: dict, annotations: list[dict]) -> bool:
    """Require exactly one annotation per known turn, with matching participants."""
    turns = [turn for session in conversation.get("sessions", [])
             for turn in session.get("turns", [])]
    expected = [turn.get("turn_id") for turn in turns]
    actual = [item.get("turn_id") for item in annotations]
    if not expected or any(not turn_id for turn_id in expected):
        return False
    if len(expected) != len(set(expected)) or len(actual) != len(expected):
        return False
    if set(actual) != set(expected):
        return False
    if str(conversation.get("schema_version", "1")).startswith("2"):
        participant_by_turn = {turn["turn_id"]: turn.get("participant_id") for turn in turns}
        if any(item.get("participant_id") != participant_by_turn.get(item.get("turn_id"))
               for item in annotations):
            return False
    return True


def _valid_final_annotation(conversation: dict, annotation: dict) -> bool:
    if not _complete_turn_annotations(conversation, annotation.get("turn_annotations", [])):
        return False
    expected = {turn.get("participant_id") for session in conversation.get("sessions", [])
                for turn in session.get("turns", [])}
    states = [item.get("participant_id") for item in annotation.get("participant_state_updates", [])]
    return bool(expected) and None not in expected and set(states) == expected and len(states) == len(expected)


_SUPPORTED_MODALITIES = {
    "cbt_beck", "person_centered_rogers", "cross_modality", "uncategorized"
}


def _resolve_record_modality(blueprint: dict | None, conversation: dict | None,
                             seed: dict) -> str:
    """Resolve a record's saved modality before stage-specific branches execute."""
    blueprint_modality = (blueprint or {}).get("modality")
    conversation_modality = (conversation or {}).get("modality")
    seed_modalities = seed.get("modality_relevance") or []
    seed_modality = seed_modalities[0] if seed_modalities else None
    values = [value for value in (blueprint_modality, conversation_modality, seed_modality)
              if value]
    invalid = [value for value in values if value not in _SUPPORTED_MODALITIES]
    if invalid:
        raise RuntimeError(f"Unsupported modality value(s) in record checkpoints/source seed: {invalid}")
    if blueprint_modality and conversation_modality and blueprint_modality != conversation_modality:
        raise RuntimeError(
            "Saved blueprint and conversation modality disagree: "
            f"{blueprint_modality!r} != {conversation_modality!r}. Refusing to relabel historical data."
        )
    modality = blueprint_modality or conversation_modality or seed_modality
    if not modality or modality == "uncategorized":
        raise RuntimeError(
            "No authoritative modality is available in the blueprint, legacy conversation, "
            "or source-seed allocation; refusing to invent a modality."
        )
    return modality


def _valid_annotation_part(conversation: dict, part: dict) -> bool:
    try:
        session_number = int(part.get("session_number", 0))
    except (TypeError, ValueError):
        return False
    sessions = conversation.get("sessions", [])
    if session_number < 1 or session_number > len(sessions):
        return False
    session = sessions[session_number - 1]
    expected_turns = [turn.get("turn_id") for turn in session.get("turns", [])]
    annotations = part.get("turn_annotations", [])
    if (not expected_turns or any(not turn_id for turn_id in expected_turns)
            or len(expected_turns) != len(set(expected_turns))
            or len(annotations) != len(expected_turns)
            or {item.get("turn_id") for item in annotations} != set(expected_turns)):
        return False
    if str(conversation.get("schema_version", "1")).startswith("2"):
        participant_by_turn = {
            turn["turn_id"]: turn.get("participant_id") for turn in session.get("turns", [])
        }
        if any(item.get("participant_id") != participant_by_turn.get(item.get("turn_id"))
               for item in annotations):
            return False
        expected_participants = set(participant_by_turn.values())
        state_ids = [item.get("participant_id") for item in
                     part.get("participant_state_updates", [])]
        if (None in expected_participants or len(state_ids) != len(expected_participants)
                or set(state_ids) != expected_participants):
            return False
    return True


def _session_participant_coverage_error(result: dict, session: dict) -> str | None:
    """Return an actionable coverage error; the dialogue participant IDs are authoritative."""
    expected_list = [turn.get("participant_id") for turn in session.get("turns", [])]
    if any(not participant_id for participant_id in expected_list):
        return "session turns contain a missing participant_id; source dialogue IDs are required"
    expected = set(expected_list)
    received = [update.get("participant_id") for update in
                result.get("participant_state_updates", [])]
    received_set = set(received)
    missing = sorted(expected - received_set)
    unexpected = sorted(received_set - expected)
    duplicates = sorted({pid for pid in received if received.count(pid) > 1})
    if missing or unexpected or duplicates or len(received) != len(expected):
        return ("participant_state_updates coverage mismatch; expected exactly one per "
                f"session participant. missing={missing}; unexpected={unexpected}; "
                f"duplicates={duplicates}; expected_ids={sorted(expected)}; received_ids={received}")
    return None


def _has_unproven_glucose_measurement(text: str) -> bool:
    """Require explicit provenance for numeric glucose values in dialogue."""
    return bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:mg\s*/\s*d[lL]|mmol\s*/\s*[lL])\b", text, re.I))


# ---------------------------------------------------------------------------
# Cooldown persistence and error classification
# ---------------------------------------------------------------------------

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _parse_datetime(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _error_text(exc: Exception) -> str:
    parts = [str(exc), type(exc).__name__]
    for attr in ("code", "type", "message", "status_code"):
        value = getattr(exc, attr, None)
        if value is not None:
            parts.append(str(value))
    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(str(body))
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            parts.append(str(response.text))
        except Exception:
            pass
    return " ".join(parts).lower()


def _response_headers(exc: Exception):
    return getattr(getattr(exc, "response", None), "headers", None) or {}


def _retry_after_seconds(exc: Exception) -> float | None:
    headers = _response_headers(exc)
    value = None
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        pass
    if value is not None:
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            try:
                from email.utils import parsedate_to_datetime
                target = parsedate_to_datetime(str(value))
                if target.tzinfo is None:
                    target = target.replace(tzinfo=timezone.utc)
                return max(0.0, (target - _utc_now()).total_seconds())
            except Exception:
                pass
    text = _error_text(exc)
    patterns = (
        (r"retry\s+in\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|s)\b", 1),
        (r"retry\s+in\s+(\d+(?:\.\d+)?)\s*(minutes?|mins?|m)\b", 60),
        (r"retry\s+in\s+(\d+(?:\.\d+)?)\s*(hours?|hrs?|h)\b", 3600),
        (r"retry\s+in\s+(\d+(?:\.\d+)?)\s*(days?|d)\b", 86400),
    )
    for pattern, multiplier in patterns:
        match = re.search(pattern, text)
        if match:
            return float(match.group(1)) * multiplier
    return None


def _is_billing_exhaustion(exc: Exception) -> bool:
    text = _error_text(exc)
    return any(x in text for x in (
        "insufficient_quota", "credit_balance_exhausted", "billing_hard_limit",
        "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
        "payment required", "billing", "out of credits",
    ))


def _is_daily_quota_exhaustion(exc: Exception) -> bool:
    text = _error_text(exc)
    return any(x in text for x in (
        "per day", "per-day", "daily quota", "daily limit", "requests per day",
        "tokens per day", "per_day", "quota exceeded for day", "requestsperday",
    ))


def _is_transient_error(exc: Exception) -> bool:
    text = _error_text(exc)
    return any(x in text for x in (
        "429", "rate limit", "ratelimit", "resource_exhausted", "too many requests",
        "504", "503", "502", "500", "server_is_overloaded", "temporarily unavailable",
        "timeout", "timed out", "connection reset", "connection error", "overloaded",
        "slow_down", "service unavailable", "bad gateway", "internal server error",
    ))


def _cooldown_path(output_dir: Path, provider: str | None = None,
                   model: str | None = None) -> Path:
    if provider is None or model is None:
        return output_dir / "corpus_cooldown.json"  # legacy single-provider marker
    suffix = __import__("hashlib").sha1(f"{provider}|{model}".encode()).hexdigest()[:10]
    return output_dir / f"corpus_cooldown_{provider}_{suffix}.json"


def _save_cooldown(output_dir: Path, provider: str, model: str,
                   retry_at: datetime, reason: str) -> None:
    _write_json_atomic(_cooldown_path(output_dir, provider, model), {
        "provider": provider, "model": model, "retry_at": _iso(retry_at),
        "reason": reason[:1500], "saved_at": _iso(_utc_now()),
    })


def _clear_cooldown(output_dir: Path, provider: str, model: str) -> None:
    path = _cooldown_path(output_dir, provider, model)
    if path.exists():
        path.unlink()


def _check_persisted_cooldown(output_dir: Path, provider: str, model: str) -> None:
    path = _cooldown_path(output_dir, provider, model)
    legacy_path = _cooldown_path(output_dir)
    if not path.exists():
        path = legacy_path
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        print(f"[corpus] WARNING: ignoring unreadable cooldown file: {path}")
        return
    if data.get("provider") != provider or data.get("model") != model:
        print("[corpus] Existing cooldown belongs to another provider/model; ignoring it.")
        return
    retry_at = _parse_datetime(data.get("retry_at", ""))
    if retry_at is None or retry_at <= _utc_now():
        _clear_cooldown(output_dir, provider, model)
        return
    remaining = int((retry_at - _utc_now()).total_seconds())
    raise ProviderCooldownError(
        f"{provider}/{model} is in cooldown until {_iso(retry_at)} "
        f"(about {remaining // 3600}h {(remaining % 3600) // 60}m remaining). "
        "Checkpoints are preserved; rerun after the cooldown."
    )


def _handle_provider_error(exc: Exception, cfg: dict, output_dir: Path,
                           provider: str, model: str, attempt: int) -> float | None:
    if _is_billing_exhaustion(exc):
        raise ProviderQuotaExhaustedError(
            f"{provider}/{model} billing/credit quota exhausted. Check provider billing. "
            f"Original error: {exc}"
        ) from exc
    daily_hours = _float_setting(cfg, "quota_daily_cooldown_hours",
                                 "QUOTA_DAILY_COOLDOWN_HOURS", 12.0, 0.1)
    max_inline_wait = _float_setting(cfg, "max_inline_retry_wait",
                                     "MAX_INLINE_RETRY_WAIT", 900.0, 1.0)
    retry_after = _retry_after_seconds(exc)
    if _is_daily_quota_exhaustion(exc):
        delay = retry_after if retry_after is not None else daily_hours * 3600
        retry_at = _utc_now() + timedelta(seconds=delay)
        _save_cooldown(output_dir, provider, model, retry_at, str(exc))
        raise ProviderCooldownError(
            f"Daily quota appears exhausted for {provider}/{model}. "
            f"Cooldown saved until {_iso(retry_at)}; checkpoints are preserved."
        ) from exc
    if not _is_transient_error(exc):
        return None
    # Rate limits honor Retry-After and use a longer capped exponential schedule;
    # transient server failures use their own shorter schedule.
    is_rate_limit = "429" in _error_text(exc) or "rate limit" in _error_text(exc)
    base = _float_setting(
        cfg,
        "rate_limit_backoff_base" if is_rate_limit else "quota_backoff_base",
        "RATE_LIMIT_BACKOFF_BASE" if is_rate_limit else "QUOTA_BACKOFF_BASE",
        30.0 if is_rate_limit else 15.0, 0.1,
    )
    maximum = _float_setting(cfg, "quota_backoff_max", "QUOTA_BACKOFF_MAX", 300.0, 1.0)
    delay = max(retry_after or 0.0, min(maximum, base * (2 ** max(0, attempt - 1))))
    delay += random.uniform(0.0, min(10.0, max(0.1, delay * 0.25)))
    if delay > max_inline_wait:
        retry_at = _utc_now() + timedelta(seconds=delay)
        _save_cooldown(output_dir, provider, model, retry_at, str(exc))
        raise ProviderCooldownError(
            f"{provider}/{model} requested a long retry delay ({delay / 60:.1f} minutes). "
            f"Cooldown saved until {_iso(retry_at)}; rerun later."
        ) from exc
    return delay


# ---------------------------------------------------------------------------
# Sequential RPM/TPM scheduler
# ---------------------------------------------------------------------------

class _RateScheduler:
    def __init__(self, cfg: dict, provider: str, model: str):
        prefix = provider.upper()
        self.rpm = _int_setting(cfg, "provider_rpm_limit", f"{prefix}_RPM_LIMIT", 0)
        self.tpm = _int_setting(cfg, "provider_tpm_limit", f"{prefix}_TPM_LIMIT", 0)
        self.min_interval = _float_setting(
            cfg, "provider_min_request_interval", f"{prefix}_MIN_REQUEST_INTERVAL", 0.0
        )
        if provider == "gemini" and self.min_interval <= 0:
            self.min_interval = _float_setting(
                cfg, "gemini_min_request_interval", "GEMINI_MIN_REQUEST_INTERVAL", 0.0
            )
        self.max_output = _int_setting(cfg, "max_output_tokens", "MAX_OUTPUT_TOKENS", 8192, 1)
        self.events: deque[tuple[float, int]] = deque()
        self.last_request = 0.0
        self._lock = threading.Lock()

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, (len(text) + 2) // 3)

    def wait_turn(self, prompt: str, output_reservation: int | None = None) -> None:
        with self._lock:
            self._wait_turn_locked(prompt, output_reservation)

    def _wait_turn_locked(self, prompt: str, output_reservation: int | None = None) -> None:
        now = time.monotonic()
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()
        reservation = max(self._estimate_tokens(prompt), output_reservation or self.max_output)
        waits = []
        if self.min_interval > 0 and self.last_request:
            waits.append(self.min_interval - (now - self.last_request))
        if self.rpm > 0 and len(self.events) >= self.rpm:
            waits.append(60 - (now - self.events[0][0]))
        used = sum(tokens for _, tokens in self.events)
        if self.tpm > 0 and used + reservation > self.tpm and self.events:
            cumulative, token_wait = used, 0.0
            for timestamp, tokens in list(self.events):
                cumulative -= tokens
                token_wait = max(0.0, 60 - (now - timestamp))
                if cumulative + reservation <= self.tpm:
                    break
            waits.append(token_wait)
        wait_seconds = max(waits, default=0.0)
        if wait_seconds > 0:
            print(
                f"[corpus] scheduler: waiting {wait_seconds:.1f}s "
                f"(RPM={self.rpm or 'unset'}, TPM={self.tpm or 'unset'}, "
                f"reserved~{reservation})", flush=True
            )
            time.sleep(wait_seconds + 0.05)
        now = time.monotonic()
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()
        self.events.append((now, reservation))
        self.last_request = now
        if self.tpm > 0 and reservation > self.tpm:
            print(
                f"[corpus] WARNING: request reservation ~{reservation} exceeds "
                f"configured TPM={self.tpm}; reduce output tokens or split the task.",
                flush=True
            )


# ---------------------------------------------------------------------------
# Provider adapters
# ---------------------------------------------------------------------------

def _compatible_credentials(cfg: dict, provider: str):
    spec = _OPENAI_COMPATIBLE[provider]
    api_key = _setting(cfg, spec["cfg_key"], spec["key"], "")
    base_url = spec.get("base")
    if spec.get("base_env"):
        base_url = _setting(cfg, spec["base_cfg"], spec["base_env"], base_url)
    if provider == "custom" and not base_url:
        raise ProviderConfigurationError("Set LLM_BASE_URL for the custom provider.")
    if not api_key and provider != "custom":
        raise ProviderConfigurationError(f"Set {spec['key']} in .env for provider {provider}.")
    return api_key or "not-needed", str(base_url).rstrip("/") if base_url else None


def _parse_model_json(raw: str, provider: str, diagnostic: str = "") -> dict:
    """Parse one JSON object; never silently accept partial/truncated JSON."""
    text = (raw or "").strip().lstrip("\ufeff")
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start and (start != 0 or end != len(text) - 1):
        candidates.append(text[start:end + 1])
    last_error = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if not isinstance(parsed, dict):
                raise ModelJSONError(
                    f"{provider} returned JSON type {type(parsed).__name__}; expected object.", raw
                )
            return parsed
        except json.JSONDecodeError as exc:
            last_error = exc
    detail = f"{provider} returned invalid JSON: {last_error}"
    if diagnostic:
        detail += f" | response diagnostic: {diagnostic}"
    raise ModelJSONError(detail, raw)


# def _call_openai_compatible(prompt: str, cfg: dict, model: str, provider: str) -> tuple[dict, str]:
#     try:
#         from openai import OpenAI
#     except ImportError as exc:
#         raise RuntimeError("OpenAI SDK missing. Install with: pip install openai") from exc
#     api_key, base_url = _compatible_credentials(cfg, provider)
#     timeout = _float_setting(cfg, "request_timeout", "REQUEST_TIMEOUT", 600.0, 1.0)
#     client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
#     max_output = _int_setting(cfg, "max_output_tokens", "MAX_OUTPUT_TOKENS", 8192, 1)
#     request_args = {
#         "model": model,
#         "messages": [
#             {"role": "system", "content": (
#                 "Return exactly one valid JSON object. No Markdown fences or commentary. "
#                 "Follow the schema in the user message."
#             )},
#             {"role": "user", "content": prompt},
#         ],
#         "max_tokens": max_output,
#     }
#     if _bool_setting(cfg, "llm_json_mode", "LLM_JSON_MODE", True):
#         request_args["response_format"] = {"type": "json_object"}
#     if _bool_setting(cfg, "llm_send_temperature", "LLM_SEND_TEMPERATURE", True):
#         request_args["temperature"] = _float_setting(cfg, "temperature", "TEMPERATURE", 0.1)
#     effort = _setting(cfg, "llm_reasoning_effort", "LLM_REASONING_EFFORT", "")
#     if effort:
#         request_args["reasoning_effort"] = str(effort)
#     response = client.chat.completions.create(**request_args)
#     choice = response.choices[0]
#     content = choice.message.content
#     if isinstance(content, list):
#         content = "".join(
#             item.get("text", "") for item in content if isinstance(item, dict)
#         )
#     if not content:
#         raise RuntimeError(f"{provider} returned an empty response")
#     finish = getattr(choice, "finish_reason", None)
#     diagnostic = f"finish_reason={finish}" if finish else ""
#     return _parse_model_json(content, provider, diagnostic), content



def _call_openai_compatible(
    prompt: str,
    cfg: dict,
    model: str,
    provider: str
) -> tuple[dict, str]:

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OpenAI SDK missing. Install with: pip install openai"
        ) from exc

    api_key, base_url = _compatible_credentials(cfg, provider)

    timeout = _float_setting(
        cfg, "request_timeout", "REQUEST_TIMEOUT", 600.0, 1.0
    )

    print(f"[DEBUG] Provider: {provider}")
    print(f"[DEBUG] Model: {model}")
    print(f"[DEBUG] Base URL: {base_url}")
    print(f"[DEBUG] API key configured: {bool(api_key)}")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=0,
    )

    max_output = _int_setting(
        cfg, "max_output_tokens", "MAX_OUTPUT_TOKENS", 16384, 1
    )

    request_args = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return exactly one valid JSON object. "
                    "No Markdown fences or commentary. "
                    "Follow the schema in the user message."
                )
            },
            {
                "role": "user",
                "content": prompt
            },
        ],
        "max_tokens": max_output,
        "temperature": _float_setting(
            cfg, "temperature", "TEMPERATURE", 0.1
        ),
        "stream": True,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": True
            }
        },
    }

    if _bool_setting(
        cfg, "llm_json_mode", "LLM_JSON_MODE", True
    ):
        request_args["response_format"] = {
            "type": "json_object"
        }

    try:
        print("[DEBUG] Sending streaming NVIDIA request...")

        stream = client.chat.completions.create(**request_args)

        content_parts = []
        reasoning_parts = []

        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            reasoning = getattr(
                delta, "reasoning_content", None
            )

            if reasoning:
                reasoning_parts.append(reasoning)

            if delta.content:
                content_parts.append(delta.content)

        content = "".join(content_parts)

        if not content.strip():
            raise RuntimeError(
                "Provider returned no final content. "
                f"Reasoning received: {len(reasoning_parts)} chunks."
            )

        print(
            f"[DEBUG] Received {len(content)} characters "
            f"of generated content."
        )

        return _parse_model_json(
            content,
            provider,
            "streaming response"
        ), content

    except Exception as exc:
        print(f"[DEBUG] Exception type: {type(exc).__name__}")
        print(f"[DEBUG] Exception: {exc}")

        cause = exc.__cause__ or exc.__context__

        if cause:
            print(
                f"[DEBUG] Underlying exception: "
                f"{type(cause).__name__}: {cause}"
            )

        raise


def _call_gemini(prompt: str, cfg: dict, model: str, schema: dict) -> tuple[dict, str]:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("Gemini SDK missing. Install with: pip install google-genai") from exc
    api_key = _setting(cfg, "gemini_api_key", "GEMINI_API_KEY", "")
    if not api_key:
        raise ProviderConfigurationError("Set GEMINI_API_KEY in .env.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema,
            temperature=_float_setting(cfg, "temperature", "TEMPERATURE", 0.1),
            max_output_tokens=_int_setting(cfg, "max_output_tokens", "MAX_OUTPUT_TOKENS", 8192, 1),
        ),
    )
    raw = response.text or ""
    if not raw:
        candidates = getattr(response, "candidates", None) or []
        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        raise RuntimeError(f"Gemini returned an empty response (finish_reason={finish})")
    candidates = getattr(response, "candidates", None) or []
    finish = getattr(candidates[0], "finish_reason", None) if candidates else None
    usage = getattr(response, "usage_metadata", None)
    diagnostic = f"finish_reason={finish}; usage={usage}" if finish or usage else ""
    return _parse_model_json(raw, "gemini", diagnostic), raw


# def _call_ollama(prompt: str, cfg: dict, model: str) -> tuple[dict, str]:
#     try:
#         import requests
#     except ImportError as exc:
#         raise RuntimeError("requests missing. Install with: pip install requests") from exc
#     url = str(_setting(cfg, "ollama_url", "OLLAMA_URL",
#                        "http://localhost:11434")).strip().rstrip("/")
#     response = requests.post(
#         f"{url}/api/generate",
#         json={
#             "model": model, "prompt": prompt, "stream": False, "format": "json",
#             "options": {
#                 "temperature": _float_setting(cfg, "temperature", "TEMPERATURE", 0.1),
#                 "num_predict": _int_setting(cfg, "max_output_tokens", "MAX_OUTPUT_TOKENS", 8192, 1),
#             },
#         },
#         timeout=_float_setting(cfg, "request_timeout", "REQUEST_TIMEOUT", 600.0, 1.0),
#     )
#     response.raise_for_status()
#     payload = response.json()
#     raw = payload.get("response", "")
#     if not raw:
#         raise RuntimeError("Ollama returned an empty response")
#     diagnostic = f"done={payload.get('done')}; done_reason={payload.get('done_reason')}"
#     return _parse_model_json(raw, "ollama", diagnostic), raw



def _call_ollama(prompt: str, cfg: dict, model: str) -> tuple[dict, str]:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "requests missing. Install with: pip install requests"
        ) from exc

    url = str(_setting(
        cfg, "ollama_url", "OLLAMA_URL",
        "http://localhost:11434"
    )).strip().rstrip("/")

    response = requests.post(
        f"{url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": _float_setting(
                    cfg, "temperature", "TEMPERATURE", 0.1
                ),
                "num_predict": _int_setting(
                    cfg, "max_output_tokens",
                    "MAX_OUTPUT_TOKENS", 4096, 1
                ),
                "num_ctx": 8192,
            },
        },
        timeout=_float_setting(
            cfg, "request_timeout", "REQUEST_TIMEOUT", 600.0, 1.0
        ),
    )

    response.raise_for_status()
    payload = response.json()
    raw = payload.get("response", "")

    if not raw:
        raise RuntimeError("Ollama returned an empty response")

    diagnostic = (
        f"done={payload.get('done')}; "
        f"done_reason={payload.get('done_reason')}"
    )

    # Detect truncated output before attempting JSON parsing.
    if payload.get("done_reason") == "length":
        raise ModelJSONError(
            "Ollama reached num_predict limit; response was truncated.",
            raw,
        )

    return _parse_model_json(raw, "ollama", diagnostic), raw


def _call_model(prompt: str, cfg: dict, schema: dict,
                provider_override: str | None = None,
                model_override: str | None = None) -> tuple[dict, str]:
    provider, model = _provider_and_model(cfg)
    provider = provider_override or provider
    if model_override:
        model = model_override
    if provider in _OPENAI_COMPATIBLE:
        return _call_openai_compatible(prompt, cfg, model, provider)
    if provider == "gemini":
        return _call_gemini(prompt, cfg, model, schema)
    if provider == "ollama":
        return _call_ollama(prompt, cfg, model)
    raise ProviderConfigurationError(f"Unsupported provider: {provider}")


# ---------------------------------------------------------------------------
# Request wrapper: retries transient errors AND malformed JSON
# ---------------------------------------------------------------------------

def _save_failed_response(output_dir: Path, label: str, attempt: int,
                          raw: str, error: str) -> None:
    failure_dir = output_dir / "corpus_failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:100]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = failure_dir / f"{safe_label}_attempt{attempt}_{stamp}.json"
    _write_json_atomic(path, {
        "label": label, "attempt": attempt, "saved_at": _iso(_utc_now()),
        "error": error[:4000], "raw_response": raw,
    })


def _request(prompt: str, cfg: dict, schema: dict, label: str,
             output_dir: Path, scheduler: _RateScheduler, validator=None) -> dict:
    stage = "blueprint" if "blueprint" in label.lower() else (
        "dialogue" if "dialogue" in label.lower() else "annotation"
    )
    provider, model = _stage_provider_model(cfg, stage)
    _validate_provider_configuration(cfg, provider)
    _check_persisted_cooldown(output_dir, provider, model)
    if isinstance(scheduler, dict):
        scheduler = scheduler.setdefault((provider, model), _RateScheduler(cfg, provider, model))
    retries = _int_setting(cfg, "corpus_retries", "CORPUS_RETRIES", 5, 1)
    schema_text = json.dumps(schema, ensure_ascii=False)
    base_prompt = (
        prompt + "\n\nReturn exactly one JSON object conforming to this schema. "
        "Do not include Markdown fences or explanatory text:\n" + schema_text
    )
    current_prompt = base_prompt
    last_error = None

    for attempt in range(1, retries + 1):
        wait_started = time.monotonic()
        scheduler.wait_turn(current_prompt)
        scheduler_wait = time.monotonic() - wait_started
        request_started = time.monotonic()
        try:
            print(f"  {label}: {provider.upper()} / {model} request {attempt}/{retries}",
                  flush=True)
            data, raw = _call_model(current_prompt, cfg, schema, provider, model)
            _append(output_dir / "corpus_response_history.jsonl", {
                "label": label, "attempt": attempt, "provider": provider, "model": model,
                "prompt_sha256": __import__("hashlib").sha256(current_prompt.encode("utf-8")).hexdigest(),
                "raw_response": raw, "received_at": _iso(_utc_now()),
            })
            if validator is not None:
                validation = validator(data)
                if validation is not True:
                    detail = validation if isinstance(validation, str) else "content requirements not met"
                    raise ModelJSONError(
                        f"Valid JSON failed content validation for {label}: {detail}.",
                        json.dumps(data, ensure_ascii=False), "content_validation",
                    )
            _append(output_dir / "generation_metrics.jsonl", {
                "record_stage": label, "provider": provider, "model": model,
                "attempt": attempt, "status": "success",
                "request_seconds": round(time.monotonic() - request_started, 3),
                "scheduler_wait_seconds": round(scheduler_wait, 3),
                "estimated_input_tokens": max(1, len(current_prompt) // 3),
                "estimated_output_tokens": max(1, len(json.dumps(data, ensure_ascii=False)) // 3),
                "measured_tokens": None, "timestamp": _iso(_utc_now()),
            })
            return data
        except (ProviderConfigurationError, ProviderQuotaExhaustedError,
                ProviderCooldownError):
            raise
        except ModelJSONError as exc:
            last_error = exc
            _append(output_dir / "generation_metrics.jsonl", {
                "record_stage": label, "provider": provider, "model": model,
                "attempt": attempt,
                "status": ("content_validation_error" if exc.category == "content_validation"
                           else "schema_validation_error" if exc.category == "schema_validation"
                           else "invalid_json"),
                "request_seconds": round(time.monotonic() - request_started, 3),
                "scheduler_wait_seconds": round(scheduler_wait, 3),
                "estimated_input_tokens": max(1, len(current_prompt) // 3),
                "estimated_output_tokens": max(1, len(exc.raw) // 3),
                "timestamp": _iso(_utc_now()),
            })
            _save_failed_response(output_dir, label, attempt, exc.raw, str(exc))
            _append(output_dir / "corpus_repair_history.jsonl", {
                "label": label, "attempt": attempt, "category": exc.category,
                "validation_error": str(exc), "prompt_sha256": __import__("hashlib").sha256(
                    current_prompt.encode("utf-8")).hexdigest(),
                "raw_response": exc.raw, "recorded_at": _iso(_utc_now()),
            })
            if attempt >= retries:
                raise RuntimeError(
                    f"{provider}/{model} response failed the {exc.category.replace('_', ' ')} "
                    f"check for {label} after "
                    f"{retries} attempts. Raw responses are in "
                    f"{output_dir / 'corpus_failures'}. Last error: {exc}"
                ) from exc
            # Use a repair instruction that matches the failure category.
            if exc.category == "content_validation":
                repair = (
                    f"The previous response was valid JSON but failed semantic/content validation: {exc}. "
                    "Repair only the specified mismatch and return the complete object. Preserve all "
                    "supported information. Never invent a participant's beliefs, emotions, intentions, "
                    "or knowledge to fill a missing state; use empty arrays and explicit uncertainty "
                    "where the source dialogue provides no supported information. Return JSON only."
                )
            elif exc.category == "schema_validation":
                repair = (
                    f"The prior JSON object did not match the required schema: {exc}. Rebuild the "
                    "complete object with every required key, correct value type, and required array "
                    "shape. Preserve supplied IDs and all supported content; do not add unsupported "
                    "facts. Return JSON only."
                )
            else:
                repair = (
                    "Your previous response was invalid JSON. Regenerate the complete object. "
                    "Escape internal quotation marks and close every object and array. Return JSON only."
                )
            repair += (f" This is repair attempt {attempt}; explicitly correct the reported issue "
                       "and do not repeat the prior invalid structure.")
            # Include precise validator feedback, so deterministic failures receive a
            # materially different, targeted repair request on the next attempt.
            current_prompt = base_prompt + "\n\nIMPORTANT REPAIR RETRY: " + repair
            delay = min(20.0, 2.0 * attempt) + random.uniform(0.0, 1.5)
            print(
                f"  [{provider}/{model}] {exc.category.replace('_', ' ')} for {label}; "
                f"saved raw response; "
                f"retrying with stricter JSON instruction in {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
        except Exception as exc:
            last_error = exc
            _append(output_dir / "generation_metrics.jsonl", {
                "record_stage": label, "provider": provider, "model": model,
                "attempt": attempt, "status": "provider_error", "error_type": type(exc).__name__,
                "request_seconds": round(time.monotonic() - request_started, 3),
                "scheduler_wait_seconds": round(scheduler_wait, 3),
                "estimated_input_tokens": max(1, len(current_prompt) // 3),
                "timestamp": _iso(_utc_now()),
            })
            if _is_billing_exhaustion(exc) or _is_daily_quota_exhaustion(exc):
                _handle_provider_error(exc, cfg, output_dir, provider, model, attempt)
            if attempt >= retries:
                _handle_provider_error(exc, cfg, output_dir, provider, model, attempt)
                raise RuntimeError(
                    f"{provider}/{model} failed after {retries} attempts for {label}: {exc}"
                ) from exc
            delay = _handle_provider_error(exc, cfg, output_dir, provider, model, attempt)
            if delay is None:
                raise RuntimeError(
                    f"Non-retryable {provider}/{model} error for {label}: {exc}"
                ) from exc
            print(
                f"  [{provider}/{model}] request failed ({type(exc).__name__}: {exc}); "
                f"retrying in {delay:.1f}s", flush=True
            )
            time.sleep(delay)
    raise RuntimeError(f"Request loop exited unexpectedly: {last_error}")


# ---------------------------------------------------------------------------
# Prompts and schemas
# ---------------------------------------------------------------------------

BLUEPRINT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING"},
        "client": {"type": "OBJECT", "properties": {
            "pseudonym": {"type": "STRING"}, "age": {"type": "INTEGER"},
            "occupation_or_role": {"type": "STRING"},
            "cultural_and_family_context": {"type": "STRING"},
            "relevant_history": {"type": "ARRAY", "items": {"type": "STRING"}},
            "strengths_and_supports": {"type": "ARRAY", "items": {"type": "STRING"}},
        }, "required": ["pseudonym", "age", "occupation_or_role",
            "cultural_and_family_context", "relevant_history", "strengths_and_supports"]},
        "presenting_problem": {"type": "STRING"},
        "beliefs": {"type": "ARRAY", "items": {"type": "STRING"}},
        "emotions": {"type": "ARRAY", "items": {"type": "STRING"}},
        "therapy_frame": {"type": "STRING"},
        "source_refs": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["title", "client", "presenting_problem", "beliefs",
                 "emotions", "therapy_frame", "source_refs"],
}

CONVERSATION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "sessions": {"type": "ARRAY", "minItems": 3, "items": {"type": "OBJECT", "properties": {
            "session_number": {"type": "INTEGER"}, "goal": {"type": "STRING"},
            "turns": {"type": "ARRAY", "minItems": 8, "items": {"type": "OBJECT", "properties": {
                "turn_id": {"type": "STRING"}, "speaker": {"type": "STRING", "enum": ["client", "therapist", "family_member", "caregiver"]},
                "text": {"type": "STRING"}, "emotional_state": {"type": "STRING"},
                "belief_state": {"type": "STRING"}}, "required": ["turn_id", "speaker", "text", "emotional_state", "belief_state"]}},
            "ending_state": {"type": "STRING"}}, "required": ["session_number", "goal", "turns", "ending_state"]}},
        "source_refs": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["sessions", "source_refs"],
}

ANNOTATION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "turn_annotations": {"type": "ARRAY", "minItems": 1, "items": {"type": "OBJECT", "properties": {
            "turn_id": {"type": "STRING"}, "participant_id": {"type": "STRING"},
            "known_facts": {"type": "ARRAY", "items": {"type": "STRING"}},
            "hypotheses": {"type": "ARRAY", "items": {"type": "OBJECT"}},
            "supporting_evidence": {"type": "ARRAY", "items": {"type": "STRING"}},
            "contradictions": {"type": "ARRAY", "items": {"type": "STRING"}},
            "confidence": {"type": "NUMBER"}, "uncertainty": {"type": "STRING"},
            "client_beliefs": {"type": "ARRAY", "items": {"type": "STRING"}},
            "therapist_decision": {"type": "STRING"}, "therapist_rationale": {"type": "STRING"},
            "intervention_consequence": {"type": "STRING"}, "emotional_change": {"type": "STRING"},
            "safety_flags": {"type": "ARRAY", "items": {"type": "STRING"}},
        }, "required": ["turn_id", "participant_id", "known_facts", "hypotheses", "supporting_evidence", "contradictions",
            "confidence", "uncertainty", "client_beliefs", "therapist_decision", "therapist_rationale",
            "intervention_consequence", "emotional_change", "safety_flags"]}},
        "session_summaries": {"type": "ARRAY", "minItems": 1, "items": {"type": "OBJECT"}},
        "participant_state_updates": {"type": "ARRAY", "minItems": 1, "items": {"type": "OBJECT", "properties": {
            "participant_id": {"type": "STRING"},
            "beliefs": {"type": "ARRAY", "items": {"type": "STRING"}},
            "emotional_state": {"type": "STRING"},
            "behavioral_intentions": {"type": "ARRAY", "items": {"type": "STRING"}},
            "knowledge_changes": {"type": "ARRAY", "items": {"type": "STRING"}},
            "evidence_refs": {"type": "ARRAY", "items": {"type": "STRING"}},
            "contradictions": {"type": "ARRAY", "items": {"type": "STRING"}},
            "uncertainty": {"type": "STRING"},
        }, "required": ["participant_id", "beliefs", "emotional_state", "behavioral_intentions",
            "knowledge_changes", "evidence_refs", "contradictions", "uncertainty"]}},
    },
    "required": ["turn_annotations", "session_summaries", "participant_state_updates"],
}


def _blueprint_prompt(seed: dict, language: str, glucose_scenario=None, medical_knowledge=None) -> str:
    return (
        "Create one original fictional counselling case blueprint in " + language +
        ". Return JSON matching the schema. Client profile must be internally "
        "consistent and include nuanced history, strengths, context, multiple "
        "competing beliefs, emotions and interpersonal dynamics. Use source only "
        "as a high-level therapy concept anchor; do not reproduce book text or "
        "imply the fictional client appears in a book. Mark uncertainty. Maintain "
        "safe, non-diagnostic framing. The client object must include pseudonym, age, "
        "occupation_or_role, cultural_and_family_context, relevant_history, and "
        "strengths_and_supports; do not leave them empty. Copy source_refs exactly "
        "from the seed. Keep glucose as the central counselling topic. Do not interpret "
        "readings, invent or state numeric glucose values or medical thresholds, diagnose, or recommend treatment changes. "
        "Distinguish patient reports, fictional measurements, and sourced medical facts; "
        "defer medical questions to a qualified professional.\n" + json.dumps({
            "therapy_seed": seed, "glucose_scenario": glucose_scenario or {},
            "verified_medical_knowledge": medical_knowledge or [],
        }, ensure_ascii=False)
    )


def _conversation_prompt(blueprint: dict, language: str, length: str,
                         modality: str) -> str:
    return (
        f"Write a realistic fictional multi-session counselling conversation in {language}. "
        f"Modality: {modality}; length profile: {length}. Return JSON with sessions, "
        "each having session_number, goal, turns array of {turn_id, speaker, text, "
        "emotional_state, belief_state}, and ending_state. Include 3-6 sessions, "
        "at least 8 substantial dialogue turns in each session, varied turn counts, client agency, and, when suitable, one clearly identified family_member or caregiver voice. Include ruptures/misunderstandings and unresolved material, "
        "and intervention consequences. CBT uses collaborative formulation and careful "
        "experiments; person-centered uses empathic reflection and non-directivity. Do not "
        "claim clinical efficacy, avoid diagnosing, handle risk disclosures by prioritizing "
        "immediate human safety assessment. Glucose must stay central to each session. Do not "
        "invent or state numeric glucose values or thresholds, interpret fictional measurements as evidence, or advise treatment "
        "changes. Refer medical questions to qualified clinicians. Preserve the supplied "
        "glucose scenario metadata and source distinctions. Keep dialogue original, not copied from source.\n"
        + json.dumps(blueprint, ensure_ascii=False)
    )


def _session_annotation_prompt(session: dict, blueprint: dict,
                               language: str, session_number: int,
                               previous_participant_states=None) -> str:
    return (
        f"Annotate ONLY session {session_number} of this fictional counselling case in "
        f"{language}. Return a JSON object with turn_annotations, session_summaries, and participant_state_updates. "
        "For every turn in this session, annotate: turn_id, known_facts, hypotheses "
        "(at least two competing interpretations where plausible), supporting_evidence "
        "(turn IDs), contradictions, confidence (0..1), uncertainty, client_beliefs, "
        "therapist_decision, therapist_rationale, intervention_consequence, emotional_change, "
        "and safety_flags. Distinguish stated, inferred, uncertain, and contradicted claims. "
        "Do not invent turn IDs or participant IDs. Copy participant_id from the corresponding dialogue turn. "
        "Include exactly one session summary with session_number, "
        "goal_progress, key_belief_changes, unresolved_issues, alliance_observations, "
        "risk_and_safety_notes. Keep the output concise enough to fit in one JSON response. "
        "PARTICIPANT COVERAGE IS EXACT: the authoritative participant IDs for this session are "
        + json.dumps(sorted({t.get("participant_id") for t in session.get("turns", [])}), ensure_ascii=False)
        + ". Return exactly one participant_state_update per listed ID: no omissions, duplicates, "
        "or other IDs. Use only the listed IDs; the dialogue turns determine this list. "
        "Also return one participant_state_update for each participant in the session, "
        "including current beliefs, emotional_state, behavioral_intentions, knowledge_changes, "
        "evidence_refs, contradictions, uncertainty. Compare with prior state and preserve "
        "belief persistence/revision; do not erase history or promote hypotheses to facts. "
        "Never invent a state to satisfy coverage: when the dialogue does not support a field, "
        "use an empty list or state that it is unknown/uncertain. "
        "Do not treat hypotheses as facts.\n"
        + json.dumps({
            "blueprint": blueprint,
            "session": session,
            "session_number": session_number,
            "previous_participant_states": previous_participant_states or [],
        }, ensure_ascii=False)
    )


# ---------------------------------------------------------------------------
# Run selection / manifest
# ---------------------------------------------------------------------------

def _make_run_directory(output_dir: Path, cfg: dict) -> Path:
    mode = str(_setting(cfg, "corpus_run_mode", "CORPUS_RUN_MODE", "resume", True)).lower()
    if mode not in ("resume", "new"):
        raise ValueError("CORPUS_RUN_MODE must be 'resume' or 'new'.")
    if mode == "resume":
        return output_dir
    run_id = str(_setting(cfg, "corpus_run_id", "CORPUS_RUN_ID", "")).strip()
    if not run_id:
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("CORPUS_RUN_ID may contain only letters, numbers, dot, underscore, hyphen.")
    run_dir = output_dir / "corpus_runs" / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"New run directory already exists and is not empty: {run_dir}. "
            "Choose a different CORPUS_RUN_ID or set CORPUS_RUN_MODE=resume."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _save_manifest(run_dir: Path, provider: str, model: str,
                   target_count: int, languages: list[str], stage_routes=None) -> None:
    path = run_dir / "corpus_run_manifest.json"
    old = {}
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            old = {}
    created = old.get("created_at", _iso(_utc_now()))
    _write_json_atomic(path, {
        "created_at": created,
        "updated_at": _iso(_utc_now()),
        "provider": provider,
        "model": model,
        "generation_routes": {
            stage: {"provider": route[0], "model": route[1]}
            for stage, route in (stage_routes or {}).items()
        },
        "target_count": target_count,
        "languages": languages,
        "record_id_pattern": "case_{1-based-index:08d}_{en|zh}",
        "count_semantics": "total target record count, not additional records",
        "completed_stages": {
            "blueprints": len(_index_rows(_read_jsonl(run_dir / "scenario_blueprints.jsonl"))),
            "conversations": len(_index_rows(_read_jsonl(run_dir / "conversations.jsonl"))),
            "annotation_parts": len(_index_rows(_read_jsonl(run_dir / "annotation_parts.jsonl"), "part_id")),
            "annotations": len(_index_rows(_read_jsonl(run_dir / "conversation_annotations.jsonl"))),
            "inference_ledger_revisions": len(_index_rows(
                _read_jsonl(run_dir / "inference_ledger.jsonl"), "ledger_event_id")),
            "participant_state_revisions": len(_index_rows(
                _read_jsonl(run_dir / "participant_state_ledger.jsonl"), "state_event_id")),
        },
    })


def _validate_provider_configuration(cfg: dict, provider: str) -> None:
    if provider == "gemini" and not _setting(cfg, "gemini_api_key", "GEMINI_API_KEY", ""):
        raise ProviderConfigurationError("Set GEMINI_API_KEY in .env.")
    if provider in _OPENAI_COMPATIBLE:
        _compatible_credentials(cfg, provider)


def _record_status(run_dir: Path, record_id: str, modality: str, language: str,
                   blueprint_complete: bool, dialogue_complete: bool,
                   sessions: list[dict], parts: dict, final_complete: bool,
                   error: str | None = None) -> None:
    """Append an auditable per-record checkpoint status without changing dataset rows."""
    statuses = {}
    failed_session = None
    if error:
        match = re.search(r"session(?:_|\s+)(\d+)", error, re.IGNORECASE)
        if match:
            failed_session = int(match.group(1))
    for number in range(1, len(sessions) + 1):
        part_id = f"{record_id}::session_{number:03d}"
        statuses[part_id] = ("complete" if part_id in parts else
                             "failed" if number == failed_session else "pending")
    bp_status = "complete" if blueprint_complete else (
        "failed" if error and "blueprint" in error.lower() else "pending")
    dialogue_status = "complete" if dialogue_complete else (
        "failed" if error and "dialogue" in error.lower() else "pending")
    final_status = ("complete" if final_complete else
                    "failed" if error and blueprint_complete and dialogue_complete and sessions
                    and all(value == "complete" for value in statuses.values()) else "pending")
    _append(run_dir / "corpus_record_status.jsonl", {
        "record_id": record_id, "modality": modality, "language": language,
        "blueprint": bp_status,
        "dialogue": dialogue_status,
        "session_annotations": statuses,
        "final_validation": final_status,
        "record_status": "complete" if final_complete else ("failed" if error else "pending"),
        "failure_reason": error, "updated_at": _iso(_utc_now()),
    })


def _mark_failure_resolved(run_dir: Path, failure_index: dict, record_id: str,
                           modality: str, language: str) -> None:
    failure = failure_index.get(record_id)
    if not failure or failure.get("resolved"):
        return
    resolution = {
        "record_id": record_id, "modality": modality, "language": language,
        "resolved": True, "resolved_at": _iso(_utc_now()),
        "previous_failure_reason": failure.get("failure_reason"),
    }
    _append(run_dir / "corpus_record_failures.jsonl", resolution)
    failure_index[record_id] = resolution


def recover_corpus(output_dir: Path, cfg: dict, batch_size: int = 5):
    """Retry all pending/failed stages from the latest run manifest checkpoints."""
    output_dir = Path(output_dir)
    run_dir = output_dir
    if not (run_dir / "corpus_run_manifest.json").exists():
        candidates = sorted((output_dir / "corpus_runs").glob("*/corpus_run_manifest.json"),
                            key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise RuntimeError(f"No corpus run manifest found under {output_dir}; run generate first.")
        run_dir = candidates[0].parent
    manifest_path = run_dir / "corpus_run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_mode = os.environ.get("CORPUS_RUN_MODE")
    os.environ["CORPUS_RUN_MODE"] = "resume"
    try:
        return generate_corpus(output_dir, cfg, int(manifest.get("target_count", 0)),
                               batch_size, manifest.get("languages"), _run_dir=run_dir)
    finally:
        if old_mode is None:
            os.environ.pop("CORPUS_RUN_MODE", None)
        else:
            os.environ["CORPUS_RUN_MODE"] = old_mode


def _stage_provider_model(cfg: dict, stage: str) -> tuple[str, str]:
    """Resolve a stage route using stage overrides, then the configured default."""
    base_provider, base_model = _provider_and_model(cfg)
    provider = str(os.getenv(f"CORPUS_{stage.upper()}_PROVIDER") or base_provider).strip().lower()
    if provider not in ("gemini", "ollama") and provider not in _OPENAI_COMPATIBLE:
        raise ProviderConfigurationError(f"Unsupported {stage} provider: {provider}")
    model = str(os.getenv(f"CORPUS_{stage.upper()}_MODEL") or "").strip()
    if not model:
        if provider == base_provider:
            model = base_model
        elif provider == "gemini":
            model = str(_setting(cfg, "gemini_model", "GEMINI_MODEL", "")).strip()
        elif provider == "ollama":
            model = str(_setting(cfg, "ollama_model", "OLLAMA_MODEL", "")).strip()
        else:
            spec = _OPENAI_COMPATIBLE[provider]
            model = str(_setting(cfg, spec["model_cfg"], spec["model"], "")).strip()
    if not model:
        raise ProviderConfigurationError(f"Configure CORPUS_{stage.upper()}_MODEL for {provider} stage routing")
    return provider, model


# ---------------------------------------------------------------------------
# Main corpus generation
# ---------------------------------------------------------------------------

def generate_corpus(output_dir: Path, cfg: dict, count: int,
                    batch_size: int, languages=None, _run_dir: Path | None = None):
    """Generate/resume records. count is the total target, not an increment."""
    _load_dotenv()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if count < 0:
        raise ValueError("count must be >= 0")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    provider, model = _provider_and_model(cfg)
    _validate_provider_configuration(cfg, provider)
    stage_routes = {
        stage: _stage_provider_model(cfg, stage)
        for stage in ("blueprint", "dialogue", "annotation")
    }
    for routed_provider, _routed_model in stage_routes.values():
        _validate_provider_configuration(cfg, routed_provider)
    run_dir = Path(_run_dir) if _run_dir is not None else _make_run_directory(output_dir, cfg)
    _check_persisted_cooldown(run_dir, provider, model)

    languages = list(languages or ["English", "Simplified Chinese"])
    if not languages:
        raise ValueError("At least one generation language is required.")

    seeds = _read_json(output_dir / "scenario_seeds.json")
    if not seeds:
        raise RuntimeError(
            f"scenario_seeds.json is empty or missing in {output_dir}. "
            "Run ingest, extract, and build first."
        )
    from .glucose_domain import SCHEMA_VERSION, make_glucose_scenario, load_verified_knowledge, load_taxonomy
    verified_medical_knowledge = load_verified_knowledge(output_dir / "glucose_knowledge.json")
    glucose_taxonomy = load_taxonomy(output_dir / "glucose_scenario_taxonomy.json")

    paths = {
        key: run_dir / f"{key}.jsonl"
        for key in (
            "scenario_blueprints", "conversations",
            "annotation_parts", "conversation_annotations", "inference_ledger",
            "participant_state_ledger",
        )
    }
    records = {key: _read_jsonl(path) for key, path in paths.items()}
    # Earlier generator versions checkpointed schema-shaped but empty objects.
    # Do not treat those placeholders as completed work; regenerate them and
    # append a better checkpoint (last row for each ID wins).
    records["scenario_blueprints"] = [r for r in records["scenario_blueprints"] if _valid_blueprint(r)]
    latest_conversations = _index_rows(
        [r for r in records["conversations"] if _valid_conversation(r)]
    )
    records["conversations"] = []
    identity_upgrades = 0
    for record_id, old_row in latest_conversations.items():
        upgraded_row = _upgrade_conversation_identity(old_row, record_id)
        if upgraded_row != old_row:
            # Append-only migration checkpoint: the previous JSONL row remains
            # intact, while resume/validation use the last normalized row.
            _append(paths["conversations"], upgraded_row)
            identity_upgrades += 1
        records["conversations"].append(upgraded_row)
    if identity_upgrades:
        print(f"[corpus] added stable session/turn/participant IDs to {identity_upgrades} legacy conversations",
              flush=True)
    valid_ids = {r["record_id"] for r in records["conversations"]}
    conversation_by_id = {r["record_id"]: r for r in records["conversations"]}
    latest_parts = _index_rows(records["annotation_parts"], "part_id")
    records["annotation_parts"] = []
    migrated_parts = 0
    for part in latest_parts.values():
        record_id = part.get("record_id")
        if record_id not in valid_ids:
            continue
        new_conversation = conversation_by_id[record_id]
        if not _valid_annotation_part(new_conversation, part):
            old_conversation = latest_conversations.get(record_id)
            repaired = (_upgrade_annotation_part_identity(old_conversation, new_conversation, part)
                        if old_conversation else None)
            if repaired is None or not _valid_annotation_part(new_conversation, repaired):
                continue
            _append(paths["annotation_parts"], repaired)
            part = repaired
            migrated_parts += 1
        records["annotation_parts"].append(part)
    if migrated_parts:
        print(f"[corpus] repaired {migrated_parts} complete legacy annotation checkpoints by stable turn ID mapping",
              flush=True)
    records["conversation_annotations"] = [r for r in records["conversation_annotations"]
                                           if r.get("record_id") in valid_ids and r.get("turn_annotations")
                                           and r.get("participant_state_updates")
                                           and _valid_final_annotation(
                                               conversation_by_id[r["record_id"]], r)]
    indexes = {key: _index_rows(rows, "part_id" if key == "annotation_parts" else "record_id")
               for key, rows in records.items()}
    failure_index = _index_rows(_read_jsonl(run_dir / "corpus_record_failures.jsonl"))
    from .inference_ledger import ledger_rows
    from .inference_ledger import participant_state_rows
    ledger_entries = _read_jsonl(paths["inference_ledger"])
    ledger_event_ids = {row.get("ledger_event_id") for row in ledger_entries}
    participant_states = _read_jsonl(paths["participant_state_ledger"])
    state_event_ids = {row.get("state_event_id") for row in participant_states}

    # count means the final desired corpus size. Existing record IDs are retained.
    queue = []
    configured_weights = _setting(cfg, "corpus_modality_weights", "CORPUS_MODALITY_WEIGHTS", "")
    if isinstance(configured_weights, str) and configured_weights.strip():
        try:
            configured_weights = json.loads(configured_weights)
        except json.JSONDecodeError as exc:
            raise ValueError("CORPUS_MODALITY_WEIGHTS must be a JSON object, e.g. "
                             '{"cbt_beck":0.5,"person_centered_rogers":0.5}.') from exc
    seed_plan = _modality_seed_plan(
        seeds, count, languages, records["scenario_blueprints"], configured_weights or None
    )
    for i in range(count):
        seed = seed_plan[i]
        language = languages[i % len(languages)]
        suffix = "en" if language.lower().startswith("english") else "zh"
        queue.append((f"case_{i + 1:08d}_{suffix}", seed, language, i))

    _save_manifest(run_dir, provider, model, count, languages, stage_routes)
    scheduler = {}
    print(
        f"[corpus] provider={provider} model={model} | run_dir={run_dir} | "
        f"target={count} | batch_size={batch_size}",
        flush=True,
    )
    print("[corpus] routes: " + " | ".join(
        f"{stage}={route[0]}/{route[1]}" for stage, route in stage_routes.items()
    ), flush=True)
    modality_plan_counts = {name: sum(1 for seed in seed_plan
                                      if (seed.get("modality_relevance") or ["uncategorized"])[0] == name)
                            for name in ("cbt_beck", "person_centered_rogers")}
    print(f"[corpus] modality source-seed pool={modality_plan_counts}; allocation weights="
          f"{configured_weights or {'cbt_beck': 0.5, 'person_centered_rogers': 0.5}}", flush=True)

    for start in range(0, len(queue), batch_size):
        batch = queue[start:start + batch_size]
        print(
            f"[corpus] batch {start // batch_size + 1}, records "
            f"{start + 1}-{start + len(batch)} of {count}", flush=True
        )

        def _process_record(record_id, seed, language, i):
            record_started = time.monotonic()
            refs = seed.get("source_refs", [])
            glucose_scenario = make_glucose_scenario(seed, i, glucose_taxonomy)
            blueprint_row = indexes["scenario_blueprints"].get(record_id)
            initial_conversation = indexes["conversations"].get(record_id)
            _record_status(
                run_dir, record_id,
                (blueprint_row or {}).get("modality") or (seed.get("modality_relevance") or ["unknown"])[0],
                language, bool(blueprint_row), bool(initial_conversation),
                (initial_conversation or {}).get("sessions", []), indexes["annotation_parts"], False,
            )

            if not blueprint_row:
                data = _request(
                    _blueprint_prompt(seed, language, glucose_scenario, verified_medical_knowledge), cfg, BLUEPRINT_SCHEMA,
                    record_id + " blueprint", run_dir, scheduler,
                )
                if not _valid_blueprint({"blueprint": data, "source_refs": refs}):
                    raise RuntimeError(f"{record_id}: model returned an incomplete blueprint; it was not checkpointed")
                medical_refs = [item["knowledge_id"] for item in verified_medical_knowledge]
                blueprint_row = {
                    "record_id": record_id,
                    "schema_version": SCHEMA_VERSION,
                    "language": language,
                    "modality": _resolve_record_modality(None, None, seed),
                    "blueprint": data,
                    "glucose_scenario": glucose_scenario,
                    "verified_medical_knowledge": verified_medical_knowledge,
                    "source_refs": refs,
                    "medical_source_refs": medical_refs,
                    "is_synthetic": True,
                    "generation_provider": stage_routes["blueprint"][0],
                    "generation_model": stage_routes["blueprint"][1],
                    "generation_stage": "blueprint",
                }
                _append(paths["scenario_blueprints"], blueprint_row)
                indexes["scenario_blueprints"][record_id] = blueprint_row
                _record_status(run_dir, record_id, blueprint_row["modality"], language,
                               True, False, [], indexes["annotation_parts"], False)

            conversation_row = indexes["conversations"].get(record_id)
            # Resolve from saved record checkpoints before branching on whether a
            # dialogue must be generated. Existing dialogues skip the branch below.
            modality = _resolve_record_modality(blueprint_row, conversation_row, seed)
            if not conversation_row:
                lengths = ["short", "medium", "long"]
                data = _request(
                    _conversation_prompt(
                        {"blueprint": blueprint_row["blueprint"], "glucose_scenario": blueprint_row.get("glucose_scenario", glucose_scenario),
                         "verified_medical_knowledge": blueprint_row.get("verified_medical_knowledge", [])}, language,
                        lengths[i % len(lengths)], modality,
                    ),
                    cfg, CONVERSATION_SCHEMA, record_id + " dialogue",
                    run_dir, scheduler,
                )
                sessions = data.get("sessions", [])
                if not _valid_conversation({"schema_version": SCHEMA_VERSION, "sessions": sessions}):
                    # Retain the blueprint and let resume retry dialogue. Never
                    # checkpoint schema-shaped empty session objects.
                    raise RuntimeError(f"{record_id}: incomplete dialogue response; blueprint checkpoint preserved. Rerun to retry dialogue.")
                participant_map = {}
                for session_number, session in enumerate(sessions, 1):
                    session.setdefault("session_id", f"{record_id}::session_{session_number:03d}")
                    for turn_number, turn in enumerate(session.get("turns", []), 1):
                        speaker = str(turn.get("speaker", "")).strip().lower()
                        participant_id = participant_map.setdefault(
                            speaker, f"{record_id}::participant::{speaker or 'unknown'}"
                        )
                        turn.setdefault("turn_id", f"{session['session_id']}::turn_{turn_number:03d}")
                        turn["participant_id"] = participant_id
                conversation_row = {
                    "record_id": record_id,
                    "schema_version": SCHEMA_VERSION,
                    "language": language,
                    "modality": modality,
                    "participants": [
                        {"participant_id": pid, "role": role, "display_name": role.title()}
                        for role, pid in participant_map.items()
                    ],
                    "sessions": sessions,
                    "glucose_scenario": blueprint_row.get("glucose_scenario", glucose_scenario),
                    "verified_medical_knowledge": blueprint_row.get("verified_medical_knowledge", []),
                    "source_refs": refs,
                    "medical_source_refs": blueprint_row.get("medical_source_refs", []),
                    "is_synthetic": True,
                    "generation_provider": stage_routes["dialogue"][0],
                    "generation_model": stage_routes["dialogue"][1],
                    "generation_stage": "dialogue",
                }
                _append(paths["conversations"], conversation_row)
                indexes["conversations"][record_id] = conversation_row
                _record_status(run_dir, record_id, modality, language, True, True,
                               sessions, indexes["annotation_parts"], False)

            # Annotation checkpoint granularity is one session. A quota interruption
            # during session N does not require re-annotating sessions 1..N-1.
            existing_parts = indexes["annotation_parts"]

            sessions = conversation_row.get("sessions", [])
            for session_index, session in enumerate(sessions, 1):
                part_id = f"{record_id}::session_{session_index:03d}"
                prior_states = {}
                for state in participant_states:
                    if state.get("record_id") == record_id:
                        prior_states[state.get("participant_id")] = state
                if part_id in existing_parts:
                    continue

                def valid_session_annotation(result):
                    if not _normalize_annotation_turns(result, session):
                        return "turn_annotations must cover each supplied turn exactly once in order"
                    if not result.get("session_summaries"):
                        return "session_summaries must contain at least one summary"
                    coverage_error = _session_participant_coverage_error(result, session)
                    return coverage_error or True

                part_data = _request(
                    _session_annotation_prompt(
                        session, blueprint_row["blueprint"], language, session_index,
                        list(prior_states.values()),
                    ),
                    cfg, ANNOTATION_SCHEMA,
                    f"{record_id} session {session_index} annotations",
                    run_dir, scheduler,
                    validator=valid_session_annotation,
                )
                part_row = {
                    "part_id": part_id,
                    "schema_version": SCHEMA_VERSION,
                    "record_id": record_id,
                    "session_number": session_index,
                    "language": language,
                    "turn_annotations": part_data.get("turn_annotations", []),
                    "session_summaries": part_data.get("session_summaries", []),
                    "participant_state_updates": part_data.get("participant_state_updates", []),
                    "source_refs": refs,
                    "generation_provider": stage_routes["annotation"][0],
                    "generation_model": stage_routes["annotation"][1],
                    "generation_stage": "annotation",
                }
                _append(paths["annotation_parts"], part_row)
                existing_parts[part_id] = part_row
                _record_status(run_dir, record_id, modality, language, True, True,
                               sessions, existing_parts, False)

                state_rows = participant_state_rows(record_id, session_index,
                    part_row["participant_state_updates"],
                    [s for s in participant_states if s.get("record_id") == record_id])
                for state_row in state_rows:
                    state_row["state_event_id"] = (
                        f"{state_row['state_id']}::session_{session_index:03d}"
                        f"::revision_{len(state_row['revision_history']):03d}"
                    )
                    if state_row["state_event_id"] not in state_event_ids:
                        _append(paths["participant_state_ledger"], state_row)
                        participant_states.append(state_row)
                        state_event_ids.add(state_row["state_event_id"])

            # Backfill and extend the append-only inference ledger by session.
            # This also recovers ledger entries if a prior run stopped after the
            # annotation part was fsynced but before the ledger was written.
            for part_id in sorted(k for k in existing_parts if k.startswith(record_id + "::session_")):
                part = existing_parts[part_id]
                session_no = int(part.get("session_number", 0))
                if part.get("participant_state_updates") and not any(
                    row.get("record_id") == record_id and row.get("session_number") == session_no
                    for row in participant_states
                ):
                    state_rows = participant_state_rows(record_id, session_no,
                        part["participant_state_updates"],
                        [s for s in participant_states if s.get("record_id") == record_id])
                    for state_row in state_rows:
                        state_row["state_event_id"] = (
                            f"{state_row['state_id']}::session_{session_no:03d}"
                            f"::revision_{len(state_row['revision_history']):03d}"
                        )
                        if state_row["state_event_id"] not in state_event_ids:
                            _append(paths["participant_state_ledger"], state_row)
                            participant_states.append(state_row)
                            state_event_ids.add(state_row["state_event_id"])
                prior = [row for row in ledger_entries if row.get("record_id") == record_id]
                new_rows = ledger_rows(record_id, int(part.get("session_number", 0)),
                                       part.get("turn_annotations", []), prior)
                for ledger_row in new_rows:
                    ledger_row["ledger_event_id"] = (
                        f"{ledger_row['inference_id']}::session_{ledger_row['last_updated_session']:03d}"
                        f"::revision_{len(ledger_row['revision_history']):03d}"
                    )
                    if ledger_row["ledger_event_id"] not in ledger_event_ids:
                        _append(paths["inference_ledger"], ledger_row)
                        ledger_entries.append(ledger_row)
                        ledger_event_ids.add(ledger_row["ledger_event_id"])

            # Merge only after every session annotation has been checkpointed.
            annotation_row = indexes["conversation_annotations"].get(record_id)
            if not annotation_row:
                parts = [
                    existing_parts[f"{record_id}::session_{n:03d}"]
                    for n in range(1, len(sessions) + 1)
                    if f"{record_id}::session_{n:03d}" in existing_parts
                ]
                if len(parts) != len(sessions):
                    raise RuntimeError(
                        f"{record_id}: only {len(parts)}/{len(sessions)} annotation "
                        "sessions are checkpointed; rerun to continue."
                    )
                annotation_row = {
                    "record_id": record_id,
                    "schema_version": SCHEMA_VERSION,
                    "language": language,
                    "turn_annotations": [
                        item for part in parts for item in part.get("turn_annotations", [])
                    ],
                    "session_summaries": [
                        item for part in parts for item in part.get("session_summaries", [])
                    ],
                    "participant_state_updates": [
                        item for part in parts for item in part.get("participant_state_updates", [])
                    ],
                    "source_refs": refs,
                    "medical_source_refs": blueprint_row.get("medical_source_refs", []),
                    "is_synthetic": True,
                    "generation_provider": "multi_stage",
                    "generation_model": None,
                    "generation_routes": {
                        stage: {"provider": route[0], "model": route[1]}
                        for stage, route in stage_routes.items()
                    },
                    "annotation_granularity": "session",
                }
                _append(paths["conversation_annotations"], annotation_row)
                indexes["conversation_annotations"][record_id] = annotation_row

            route_summary = ", ".join(
                f"{stage}={route[0]}/{route[1]}" for stage, route in stage_routes.items()
            )
            _record_status(run_dir, record_id, modality, language, True, True,
                           sessions, existing_parts, True)
            _append(run_dir / "generation_metrics.jsonl", {
                "record_id": record_id, "record_stage": "record_total",
                "provider": "multi_stage", "model": None,
                "generation_routes": {
                    stage: {"provider": route[0], "model": route[1]}
                    for stage, route in stage_routes.items()
                }, "status": "complete",
                "record_seconds": round(time.monotonic() - record_started, 3),
                "timestamp": _iso(_utc_now()),
            })
            try:
                _mark_failure_resolved(run_dir, failure_index, record_id, modality, language)
            except Exception:
                pass  # The complete record checkpoint remains authoritative.
            print(f"[corpus] {record_id} complete ({language}) [{route_summary}]", flush=True)

        def process_record(record_id, seed, language, i):
            try:
                _process_record(record_id, seed, language, i)
            except Exception as exc:
                bp = indexes["scenario_blueprints"].get(record_id)
                conversation = indexes["conversations"].get(record_id)
                annotation = indexes["conversation_annotations"].get(record_id)
                if _has_durable_complete_record(bp, conversation, annotation):
                    # All durable dataset stages are valid. A reporting/metrics
                    # failure after checkpointing must not relabel the record failed.
                    modality = _resolve_record_modality(bp, conversation, seed)
                    try:
                        _record_status(run_dir, record_id, modality, language, True, True,
                                       conversation.get("sessions", []), indexes["annotation_parts"], True)
                    except Exception:
                        pass
                    try:
                        _mark_failure_resolved(run_dir, failure_index, record_id, modality, language)
                    except Exception:
                        pass
                    print(f"[corpus] {record_id} data is complete; bookkeeping warning: {exc}", flush=True)
                    return
                parts = indexes["annotation_parts"]
                session_rows = conversation.get("sessions", []) if conversation else []
                try:
                    modality = _resolve_record_modality(bp, conversation, seed)
                except Exception:
                    modality = "unknown"
                _record_status(
                    run_dir, record_id, modality, language, bool(bp), bool(conversation),
                    session_rows, parts,
                    record_id in indexes["conversation_annotations"], str(exc),
                )
                failure_row = {
                    "record_id": record_id, "modality": modality, "language": language,
                    "error_type": type(exc).__name__, "failure_reason": str(exc),
                    "updated_at": _iso(_utc_now()),
                }
                _append(run_dir / "corpus_record_failures.jsonl", failure_row)
                failure_index[record_id] = failure_row
                print(f"[corpus] {record_id} FAILED; checkpoints preserved: {exc}", flush=True)

        workers = _int_setting(cfg, "corpus_max_concurrency", "CORPUS_MAX_CONCURRENCY", 1, 1)
        workers = min(workers, len(batch))
        if workers == 1:
            for record_args in batch:
                process_record(*record_args)
        else:
            print(f"[corpus] running up to {workers} independent records concurrently", flush=True)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="corpus-record") as pool:
                futures = [pool.submit(process_record, *record_args) for record_args in batch]
                for future in as_completed(futures):
                    future.result()  # process_record records failures and continues safely

        _save_manifest(run_dir, provider, model, count, languages, stage_routes)

    _save_manifest(run_dir, provider, model, count, languages, stage_routes)
    print(
        "[corpus] generation finished. "
        f"blueprints={len(indexes['scenario_blueprints'])}, "
        f"conversations={len(indexes['conversations'])}, "
        f"annotation_parts={len(indexes['annotation_parts'])}, "
        f"annotations={len(indexes['conversation_annotations'])}",
        flush=True,
    )
    print(f"[corpus] artifacts saved in: {run_dir}", flush=True)
    return run_dir


# ---------------------------------------------------------------------------
# Corpus validation
# ---------------------------------------------------------------------------

def validate_corpus(output_dir: Path):
    """Validate the corpus files in the supplied run directory."""
    output_dir = Path(output_dir)
    blueprints = _read_jsonl(output_dir / "scenario_blueprints.jsonl")
    conversations = _read_jsonl(output_dir / "conversations.jsonl")
    annotations = _read_jsonl(output_dir / "conversation_annotations.jsonl")
    annotation_parts = _read_jsonl(output_dir / "annotation_parts.jsonl")
    errors = []

    maps = [
        _index_rows(blueprints),
        _index_rows(conversations),
        _index_rows(annotations),
    ]
    part_index = _index_rows(annotation_parts, "part_id")
    blueprint_ids, conversation_ids, annotation_ids = (set(index) for index in maps)
    for record_id in sorted(conversation_ids - blueprint_ids):
        errors.append(f"{record_id}: conversation has no blueprint checkpoint")
    for record_id in sorted(annotation_ids - conversation_ids):
        errors.append(f"{record_id}: annotations have no conversation")
    for record_id, blueprint in maps[0].items():
        if not _valid_blueprint(blueprint):
            errors.append(f"{record_id}: invalid or incomplete blueprint")

    for record_id, blueprint in maps[0].items():
        conversation = maps[1].get(record_id)
        annotation = maps[2].get(record_id)
        if not blueprint.get("source_refs"):
            errors.append(f"{record_id}: missing source refs")
        if not conversation:
            errors.append(f"{record_id}: missing conversation")
        else:
            sessions = conversation.get("sessions", [])
            if not _valid_conversation(conversation):
                errors.append(f"{record_id}: invalid or incomplete conversation")
            if not conversation.get("source_refs"):
                errors.append(f"{record_id}: conversation missing source refs")
            blueprint_modality = blueprint.get("modality")
            if blueprint_modality != conversation.get("modality"):
                errors.append(f"{record_id}: blueprint/conversation modality mismatch")
            modality = blueprint_modality
            source_text = " ".join(map(str, blueprint.get("source_refs", []))).lower()
            if modality == "person_centered_rogers" and not any(
                    token in source_text for token in ("rogers", "client_centered", "client-centred", "person_centered")):
                errors.append(f"{record_id}: Rogers modality lacks Rogers source trace")
            if modality == "cbt_beck" and not any(
                    token in source_text for token in ("beck", "cbt", "cognitive")):
                errors.append(f"{record_id}: CBT modality lacks Beck source trace")
            if len(sessions) < 2:
                errors.append(f"{record_id}: fewer than two sessions")
            all_turn_ids = [turn.get("turn_id") for session in sessions
                            for turn in session.get("turns", [])]
            if conversation.get("schema_version", "1") != "1":
                if any(not turn_id for turn_id in all_turn_ids):
                    errors.append(f"{record_id}: turn missing turn_id")
                if len(all_turn_ids) != len(set(all_turn_ids)):
                    errors.append(f"{record_id}: duplicate turn IDs")
            for session_index, session in enumerate(sessions, 1):
                if not session.get("turns"):
                    errors.append(f"{record_id}: session {session_index} without turns")
                if str(conversation.get("schema_version", "1")).startswith("2"):
                    part_id = f"{record_id}::session_{session_index:03d}"
                    part = part_index.get(part_id)
                    if not part:
                        errors.append(f"{record_id}: missing annotation part for session {session_index}")
                    else:
                        expected_session_turns = {turn.get("turn_id") for turn in session.get("turns", [])}
                        actual_session_turns = {item.get("turn_id") for item in part.get("turn_annotations", [])}
                        if expected_session_turns != actual_session_turns:
                            errors.append(f"{record_id}: session {session_index} annotation coverage mismatch")
                        state_list = [item.get("participant_id") for item in
                                      part.get("participant_state_updates", [])]
                        state_ids = set(state_list)
                        session_participants = {turn.get("participant_id") for turn in session.get("turns", [])}
                        if (state_ids != session_participants or
                                len(state_list) != len(session_participants)):
                            errors.append(f"{record_id}: session {session_index} participant state coverage is not exact")
                for turn in session.get("turns", []):
                    if conversation.get("schema_version", "1") != "1" and not turn.get("participant_id"):
                        errors.append(f"{record_id}: turn missing participant_id")
            if annotation:
                expected = {turn.get("turn_id") for s in sessions for turn in s.get("turns", [])}
                actual = [item.get("turn_id") for item in annotation.get("turn_annotations", [])]
                if expected and set(actual) != expected:
                    errors.append(f"{record_id}: annotation turn coverage mismatch ({len(set(actual))}/{len(expected)})")
                if len(actual) != len(set(actual)):
                    errors.append(f"{record_id}: duplicate turn annotations")
                if conversation.get("schema_version", "1") != "1":
                    participant_by_turn = {
                        turn.get("turn_id"): turn.get("participant_id")
                        for session in sessions for turn in session.get("turns", [])
                    }
                    if any(item.get("participant_id") != participant_by_turn.get(item.get("turn_id"))
                           for item in annotation.get("turn_annotations", [])):
                        errors.append(f"{record_id}: annotation participant IDs do not match turns")
                    expected_participants = {turn.get("participant_id") for session in sessions
                                             for turn in session.get("turns", [])}
                    state_list = [item.get("participant_id") for item in
                                  annotation.get("participant_state_updates", [])]
                    if (set(state_list) != expected_participants or
                            len(state_list) != len(expected_participants)):
                        errors.append(f"{record_id}: participant state coverage is not exact")
            glucose = conversation.get("glucose_scenario")
            if glucose and (not glucose.get("primary_glucose_topic") or
                            not glucose.get("medical_safety_constraints")):
                errors.append(f"{record_id}: incomplete glucose scenario extension")
        if not annotation:
            errors.append(f"{record_id}: missing annotations")
        elif not annotation.get("turn_annotations"):
            errors.append(f"{record_id}: no turn annotations")

    for record_id in sorted(blueprint_ids - conversation_ids):
        errors.append(f"{record_id}: blueprint has no conversation")

    for issue in errors:
        print("ERROR:", issue)
    ledger = _read_jsonl(output_dir / "inference_ledger.jsonl")
    state_ledger = _read_jsonl(output_dir / "participant_state_ledger.jsonl")
    known_turns = {
        turn.get("turn_id") for row in conversations
        for session in row.get("sessions", []) for turn in session.get("turns", [])
    }
    known_participants = {
        p.get("participant_id") for row in conversations for p in row.get("participants", [])
    }
    for item in ledger:
        if item.get("participant_id") not in known_participants:
            errors.append(f"{item.get('record_id')}: inference ledger references unknown participant")
        if any(ref not in known_turns for ref in item.get("evidence_refs", []) if ref.startswith("case_")):
            errors.append(f"{item.get('record_id')}: inference ledger references unknown turn")
    for item in state_ledger:
        if item.get("participant_id") not in known_participants:
            errors.append(f"{item.get('record_id')}: state ledger references unknown participant")
    bad_ledger = [row for row in ledger if row.get("status") not in
                  {"newly_observed", "unverified", "supported", "contradicted", "revised", "resolved", "unresolved"}]
    if bad_ledger:
        print(f"ERROR: {len(bad_ledger)} inference ledger rows have invalid status")
        errors.extend(["inference ledger contains invalid status"])
    print(f"Corpus validation: {len(errors)} error(s); {len(maps[1])} conversations; "
          f"{len(ledger)} inference revisions; {len(state_ledger)} participant-state revisions")
    return not errors


def audit_corpus(output_dir: Path) -> dict:
    """Write descriptive, non-clinical corpus coverage and integrity metrics."""
    output_dir = Path(output_dir)
    blueprints = list(_index_rows(_read_jsonl(output_dir / "scenario_blueprints.jsonl")).values())
    conversations = list(_index_rows(_read_jsonl(output_dir / "conversations.jsonl")).values())
    annotations = list(_index_rows(_read_jsonl(output_dir / "conversation_annotations.jsonl")).values())
    annotation_index = _index_rows(annotations)
    lang, modality, topics, source_counts, session_counts = {}, {}, {}, {}, {}
    modality_language, modality_sources = {}, {}
    records = {"total": len(conversations), "synthetic": 0, "with_source_refs": 0,
               "with_glucose_metadata": 0, "with_medical_sources": 0}
    turn_total = annotation_total = complete_records = 0
    duplicate_hashes = {}
    for row in conversations:
        records["synthetic"] += bool(row.get("is_synthetic"))
        records["with_source_refs"] += bool(row.get("source_refs"))
        records["with_medical_sources"] += bool(row.get("medical_source_refs"))
        glucose = row.get("glucose_scenario") or {}
        records["with_glucose_metadata"] += bool(glucose)
        topic = glucose.get("primary_glucose_topic", "legacy_or_missing")
        topics[topic] = topics.get(topic, 0) + 1
        language = row.get("language", "unknown")
        lang[language] = lang.get(language, 0) + 1
        modality_name = row.get("modality", "unknown")
        modality[modality_name] = modality.get(modality_name, 0) + 1
        modality_language.setdefault(modality_name, {})
        modality_language[modality_name][language] = modality_language[modality_name].get(language, 0) + 1
        for ref in row.get("source_refs", []):
            source_counts[ref] = source_counts.get(ref, 0) + 1
            modality_sources.setdefault(modality_name, {})
            modality_sources[modality_name][ref] = modality_sources[modality_name].get(ref, 0) + 1
        sessions = row.get("sessions", [])
        session_counts[str(len(sessions))] = session_counts.get(str(len(sessions)), 0) + 1
        turn_ids = [t.get("turn_id") for s in sessions for t in s.get("turns", []) if t.get("turn_id")]
        annotation = annotation_index.get(row.get("record_id"), {})
        covered = {a.get("turn_id") for a in annotation.get("turn_annotations", []) if a.get("turn_id")}
        turn_total += len(turn_ids)
        annotation_total += len(covered & set(turn_ids))
        if turn_ids and len(turn_ids) == len(set(turn_ids)) and set(turn_ids) <= covered:
            complete_records += 1
        canonical = json.dumps(row.get("sessions", []), sort_keys=True, ensure_ascii=False)
        fingerprint = __import__("hashlib").sha256(canonical.encode("utf-8")).hexdigest()
        duplicate_hashes[fingerprint] = duplicate_hashes.get(fingerprint, 0) + 1
    duplicates = sum(count - 1 for count in duplicate_hashes.values() if count > 1)
    failures = _index_rows(_read_jsonl(output_dir / "corpus_record_failures.jsonl"))
    failure_by_modality = {}
    for item in failures.values():
        if item.get("resolved"):
            continue
        name = item.get("modality", "unknown")
        failure_by_modality[name] = failure_by_modality.get(name, 0) + 1
    status_rows = _index_rows(_read_jsonl(output_dir / "corpus_record_status.jsonl"))
    pending_by_modality = {}
    for item in status_rows.values():
        if item.get("record_status") != "complete":
            name = item.get("modality", "unknown")
            pending_by_modality[name] = pending_by_modality.get(name, 0) + 1
    modality_errors = []
    blueprint_index = _index_rows(blueprints)
    for row in conversations:
        rid = row.get("record_id")
        bp = blueprint_index.get(rid, {})
        name = bp.get("modality")
        if name != row.get("modality"):
            modality_errors.append(f"{rid}: blueprint/conversation modality mismatch")
        refs = " ".join(map(str, bp.get("source_refs", []))).lower()
        if (name == "person_centered_rogers" and not any(
                token in refs for token in ("rogers", "client_centered", "client-centred", "person_centered"))):
            modality_errors.append(f"{rid}: Rogers source trace missing")
        if name == "cbt_beck" and not any(token in refs for token in ("beck", "cbt", "cognitive")):
            modality_errors.append(f"{rid}: Beck source trace missing")
    report = {
        "report_version": "1.0.0", "is_clinical_quality_assessment": False,
        "records": records, "blueprints": len(blueprints), "annotations": len(annotations),
        "language_distribution": lang, "modality_distribution": modality,
        "modality_language_distribution": modality_language,
        "modality_source_reference_frequency": modality_sources,
        "failed_records_by_modality": failure_by_modality,
        "pending_or_incomplete_records_by_modality": pending_by_modality,
        "modality_validation_failures": modality_errors,
        "glucose_topic_distribution": topics, "session_count_distribution": session_counts,
        "source_reference_frequency": source_counts,
        "turn_annotation_coverage": round(annotation_total / turn_total, 4) if turn_total else 0.0,
        "records_with_complete_turn_annotations": complete_records,
        "exact_duplicate_conversation_count": duplicates,
        "interpretation": "Coverage and structural indicators only; not evidence of medical correctness, modality fidelity, realism, or clinical suitability.",
    }
    _write_json_atomic(output_dir / "corpus_quality_report.json", report)
    _write_json_atomic(output_dir / "corpus_modality_report.json", {
        "completed_conversations": len(conversations),
        "counts": modality,
        "percentages": {name: round(count / len(conversations) * 100, 2)
                        for name, count in modality.items()} if conversations else {},
        "language_counts": modality_language,
        "failed_records_by_modality": failure_by_modality,
        "source_reference_frequency": modality_sources,
        "validation_errors": modality_errors,
        "quality_limit": "Source and structural checks are deterministic; semantic fidelity still requires expert review.",
    })
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[corpus] audit written: {output_dir / 'corpus_quality_report.json'}")
    return report
