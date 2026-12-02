import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pathlib import Path

from therapy_pipeline.glucose_domain import (
    GLUCOSE_TAXONOMY, SCHEMA_VERSION, load_verified_knowledge, load_taxonomy,
    make_glucose_scenario,
)
from therapy_pipeline.inference_ledger import ledger_rows, participant_state_rows
from therapy_pipeline.corpus import (
    _valid_conversation, audit_corpus, _balanced_seed_plan, _append,
    _read_jsonl, _request, _has_unproven_glucose_measurement,
    _complete_turn_annotations, _valid_annotation_part,
    _upgrade_conversation_identity, _normalize_annotation_turns,
    _upgrade_annotation_part_identity,
)
from therapy_pipeline.migration import migrate_corpus


class GlucoseDomainTests(unittest.TestCase):
    def test_scenario_has_safety_and_preserves_therapy_trace(self):
        seed = {"source_refs": ["beck.pdf:p.1:chunk=x"], "typical_thoughts_or_feelings": ["worry"]}
        row = make_glucose_scenario(seed, 0)
        self.assertEqual(row["therapy_source_refs"], seed["source_refs"])
        self.assertIn(row["primary_glucose_topic"], GLUCOSE_TAXONOMY)
        self.assertEqual(row["measurement_records"], [])
        self.assertTrue(row["medical_safety_constraints"])
        self.assertEqual(SCHEMA_VERSION, "2.0.0")

    def test_unverified_knowledge_is_not_returned(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "knowledge.json"
            path.write_text(json.dumps([{"knowledge_id": "x", "verification_status": "pending_review"}]))
            self.assertEqual(load_verified_knowledge(path), [])

    def test_verified_item_requires_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "knowledge.json"
            path.write_text(json.dumps([{"knowledge_id": "x", "verification_status": "verified"}]))
            with self.assertRaises(ValueError):
                load_verified_knowledge(path)

    def test_ledger_keeps_hypothesis_unverified_and_revisions(self):
        annotations = [{
            "participant_id": "case::client", "turn_id": "turn-1",
            "known_facts": ["client reports worry"], "confidence": 0.4,
            "uncertainty": "limited evidence", "hypotheses": [
                {"claim": "reading may trigger anxiety", "subject": "belief", "supporting_evidence": ["turn-1"]}
            ],
        }]
        first = ledger_rows("case", 1, annotations)
        second = ledger_rows("case", 2, annotations, first)
        self.assertEqual(first[0]["inference_id"], second[0]["inference_id"])
        self.assertEqual(second[0]["status"], "unverified")
        self.assertEqual(second[0]["first_observed_session"], 1)
        self.assertEqual(second[0]["last_updated_session"], 2)
        self.assertEqual(len(second[0]["revision_history"]), 2)

    def test_participant_state_is_independent_and_revised_over_sessions(self):
        prior = participant_state_rows("case", 1, [{
            "participant_id": "case::client", "beliefs": ["reading means failure"],
            "emotional_state": "anxious", "evidence_refs": ["turn-1"],
        }])
        updated = participant_state_rows("case", 2, [{
            "participant_id": "case::client", "beliefs": ["I am unsure what this reading means"],
            "emotional_state": "still worried", "evidence_refs": ["turn-8"],
        }, {
            "participant_id": "case::caregiver", "beliefs": ["I should help without taking control"],
            "emotional_state": "concerned", "evidence_refs": ["turn-9"],
        }], prior)
        patient = next(row for row in updated if row["participant_id"] == "case::client")
        caregiver = next(row for row in updated if row["participant_id"] == "case::caregiver")
        self.assertEqual(patient["state_id"], prior[0]["state_id"])
        self.assertEqual(len(patient["revision_history"]), 2)
        self.assertEqual(len(caregiver["revision_history"]), 1)

    def test_legacy_conversation_shape_remains_readable(self):
        legacy = {"sessions": [{"turns": [
            {"speaker": "client", "text": "I feel worried."},
            {"speaker": "therapist", "text": "What feels most concerning?"},
            {"speaker": "client", "text": "The number changed."},
            {"speaker": "therapist", "text": "What meaning did you give it?"},
        ]}, {"turns": [
            {"speaker": "client", "text": "I still feel uncertain."},
            {"speaker": "therapist", "text": "What would help clarify this?"},
            {"speaker": "client", "text": "I can ask my clinician."},
            {"speaker": "therapist", "text": "That sounds like a useful next step."},
        ]}]}
        self.assertTrue(_valid_conversation(legacy))

    def test_corpus_audit_reports_annotation_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            conversation = {
                "record_id": "case1", "language": "English", "modality": "cbt_beck",
                "is_synthetic": True, "source_refs": ["book:p1"],
                "glucose_scenario": {"primary_glucose_topic": "monitoring_anxiety"},
                "sessions": [{"turns": [{"turn_id": "t1", "text": "I feel worried."}]}],
            }
            annotation = {"record_id": "case1", "turn_annotations": [{"turn_id": "t1"}]}
            (root / "conversations.jsonl").write_text(json.dumps(conversation) + "\n", encoding="utf-8")
            (root / "conversation_annotations.jsonl").write_text(json.dumps(annotation) + "\n", encoding="utf-8")
            report = audit_corpus(root)
            self.assertEqual(report["turn_annotation_coverage"], 1.0)
            self.assertEqual(report["records"]["with_glucose_metadata"], 1)
            self.assertTrue((root / "corpus_quality_report.json").exists())

    def test_seed_plan_round_robins_sources_and_modalities(self):
        seeds = [
            {"seed_id": "a1", "modality_relevance": ["cbt_beck"], "source_refs": ["beck_en.pdf:p1"]},
            {"seed_id": "a2", "modality_relevance": ["cbt_beck"], "source_refs": ["beck_en.pdf:p2"]},
            {"seed_id": "b1", "modality_relevance": ["person_centered_rogers"], "source_refs": ["rogers_zh.pdf:p1"]},
        ]
        plan = _balanced_seed_plan(seeds, 6)
        self.assertEqual(len(plan), 6)
        self.assertEqual([plan[0]["seed_id"], plan[1]["seed_id"], plan[2]["seed_id"]], ["a1", "b1", "a2"])

    def test_custom_taxonomy_is_additive_and_unique(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "taxonomy.json"
            path.write_text(json.dumps(["family_conflict", "monitoring_anxiety"]))
            topics = load_taxonomy(path)
            self.assertIn("family_conflict", topics)
            self.assertEqual(topics.count("monitoring_anxiety"), 1)

    def test_concurrent_jsonl_appends_are_atomic(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.jsonl"
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda i: _append(path, {"id": i, "text": "测试"}), range(100)))
            rows = _read_jsonl(path)
            self.assertEqual(len(rows), 100)
            self.assertEqual({row["id"] for row in rows}, set(range(100)))

    def test_stage_routing_overrides_base_model(self):
        cfg = {"provider": "ollama", "ollama_model": "base-model", "ollama_url": "http://localhost:11434",
               "request_timeout": 1, "corpus_retries": 1, "max_output_tokens": 100}
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {
            "LLM_PROVIDER": "ollama",
            "CORPUS_BLUEPRINT_PROVIDER": "ollama", "CORPUS_BLUEPRINT_MODEL": "fast-model",
        }, clear=False):
            with patch("therapy_pipeline.corpus._call_model", return_value=({"ok": True}, "{}")) as call:
                result = _request("prompt", cfg, {"type": "OBJECT"}, "case blueprint",
                                  Path(temp), {})
            self.assertEqual(result, {"ok": True})
            self.assertEqual(call.call_args.args[3:], ("ollama", "fast-model"))

    def test_numeric_glucose_values_need_provenance(self):
        self.assertTrue(_has_unproven_glucose_measurement("My meter says 145 mg/dL."))
        self.assertTrue(_has_unproven_glucose_measurement("The app displayed 8.2 mmol/L."))
        self.assertFalse(_has_unproven_glucose_measurement("I feel anxious when the graph changes."))

    def test_resume_recognizes_incomplete_and_duplicate_annotation_checkpoints(self):
        conversation = {"schema_version": "2.0.0", "sessions": [{"turns": [
            {"turn_id": "t1", "participant_id": "client"},
            {"turn_id": "t2", "participant_id": "therapist"},
        ]}]}
        valid = [
            {"turn_id": "t1", "participant_id": "client"},
            {"turn_id": "t2", "participant_id": "therapist"},
        ]
        self.assertTrue(_complete_turn_annotations(conversation, valid))
        self.assertFalse(_complete_turn_annotations(conversation, [
            {"turn_id": "t1", "participant_id": "client"},
            {"turn_id": "t1", "participant_id": "client"},
        ]))
        self.assertTrue(_valid_annotation_part(conversation, {
            "session_number": 1, "turn_annotations": valid,
            "participant_state_updates": [{"participant_id": "client"},
                                           {"participant_id": "therapist"}],
        }))

    def test_legacy_conversation_identity_upgrade_and_alias_reconciliation(self):
        legacy = {"sessions": [
            {"turns": [{"turn_id": "t1", "speaker": "client", "text": "A"},
                       {"turn_id": "t2", "speaker": "therapist", "text": "B"}]},
            {"turns": [{"turn_id": "t1", "speaker": "client", "text": "C"},
                       {"turn_id": "t2", "speaker": "therapist", "text": "D"}]},
        ]}
        upgraded = _upgrade_conversation_identity(legacy, "case-legacy")
        turns = [turn for session in upgraded["sessions"] for turn in session["turns"]]
        self.assertEqual(len({turn["turn_id"] for turn in turns}), 4)
        self.assertTrue(all(turn.get("participant_id") for turn in turns))
        result = {"turn_annotations": [
            {"turn_id": "t1", "participant_id": "wrong"},
            {"turn_id": "t2", "participant_id": "wrong"},
        ]}
        self.assertTrue(_normalize_annotation_turns(result, upgraded["sessions"][0]))
        self.assertEqual([item["turn_id"] for item in result["turn_annotations"]],
                         [turn["turn_id"] for turn in upgraded["sessions"][0]["turns"]])
        self.assertEqual([item["participant_id"] for item in result["turn_annotations"]],
                         [turn["participant_id"] for turn in upgraded["sessions"][0]["turns"]])
        old_part = {
            "part_id": "case-legacy::session_001", "record_id": "case-legacy",
            "session_number": 1,
            "turn_annotations": [
                {"turn_id": "1", "participant_id": "case-legacy::participant::client",
                 "supporting_evidence": ["1"]},
                {"turn_id": "2", "participant_id": "case-legacy::participant::therapist",
                 "supporting_evidence": ["2"]},
            ],
            "session_summaries": [{"session_number": 1}],
            "participant_state_updates": [
                {"participant_id": "case-legacy::participant::client"},
                {"participant_id": "case-legacy::participant::therapist"},
            ],
        }
        repaired = _upgrade_annotation_part_identity(legacy, upgraded, old_part)
        self.assertIsNotNone(repaired)
        self.assertTrue(_valid_annotation_part(upgraded, repaired))
        self.assertEqual(repaired["turn_annotations"][0]["supporting_evidence"],
                         [upgraded["sessions"][0]["turns"][0]["turn_id"]])

    def test_migration_copies_and_adds_stable_ids_without_touching_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / "legacy"; destination = root / "migrated"
            source.mkdir()
            dialogue = {"record_id": "case-old", "sessions": [{"turns": [
                {"speaker": "client", "text": "I feel worried."},
                {"speaker": "therapist", "text": "Tell me more."},
            ]}]}
            (source / "conversations.jsonl").write_text(json.dumps(dialogue) + "\n", encoding="utf-8")
            result = migrate_corpus(source, destination)
            migrated = _read_jsonl(destination / "conversations.jsonl")[0]
            self.assertEqual(result["originals_modified"], False)
            self.assertEqual(dialogue["sessions"][0]["turns"][0].get("turn_id"), None)
            self.assertEqual(migrated["sessions"][0]["turns"][0]["participant_id"], "case-old::participant::client")
            self.assertEqual(migrated["schema_version"], "1.0.0")


if __name__ == "__main__":
    unittest.main()
