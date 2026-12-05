import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from therapy_pipeline import corpus
from therapy_pipeline.extract import normalize_extraction
from therapy_pipeline.models import ChunkExtraction, ScenarioSeed


class NoWaitScheduler:
    def wait_turn(self, prompt):
        return None


def _annotation(ids):
    return {
        "participant_state_updates": [{
            "participant_id": participant_id, "beliefs": [], "emotional_state": "unknown",
            "behavioral_intentions": [], "knowledge_changes": [], "evidence_refs": [],
            "contradictions": [], "uncertainty": "not stated",
        } for participant_id in ids]
    }


class CorpusRecoveryTests(unittest.TestCase):
    def test_participant_updates_require_exact_coverage(self):
        session = {"turns": [{"participant_id": "client"}, {"participant_id": "therapist"}]}
        self.assertIn("missing=['therapist']", corpus._session_participant_coverage_error(
            _annotation(["client"]), session))
        self.assertIn("unexpected=['stranger']", corpus._session_participant_coverage_error(
            _annotation(["client", "therapist", "stranger"]), session))
        self.assertIn("duplicates=['client']", corpus._session_participant_coverage_error(
            _annotation(["client", "client", "therapist"]), session))
        self.assertIsNone(corpus._session_participant_coverage_error(
            _annotation(["client", "therapist"]), session))

    def test_partial_final_annotation_is_not_complete(self):
        conversation = {"schema_version": "2.0.0", "sessions": [{"turns": [
            {"turn_id": "t1", "participant_id": "client"},
            {"turn_id": "t2", "participant_id": "therapist"},
        ]}]}
        annotation = {"turn_annotations": [
            {"turn_id": "t1", "participant_id": "client"},
            {"turn_id": "t2", "participant_id": "therapist"},
        ], "participant_state_updates": [{"participant_id": "client"}]}
        self.assertFalse(corpus._valid_final_annotation(conversation, annotation))
        annotation["participant_state_updates"].append({"participant_id": "therapist"})
        self.assertTrue(corpus._valid_final_annotation(conversation, annotation))

    def test_resolved_modality_covers_bilingual_and_both_therapies(self):
        for language in ("English", "Simplified Chinese"):
            for modality in ("cbt_beck", "person_centered_rogers"):
                with self.subTest(language=language, modality=modality):
                    bp = {"modality": modality}
                    conversation = {"modality": modality, "language": language}
                    seed = {"modality_relevance": [modality]}
                    self.assertEqual(corpus._resolve_record_modality(bp, conversation, seed), modality)

    def test_legacy_modality_resolution_uses_saved_conversation_then_seed(self):
        seed = {"modality_relevance": ["person_centered_rogers"]}
        self.assertEqual(corpus._resolve_record_modality(None, {"modality": "cbt_beck"}, seed),
                         "cbt_beck")
        self.assertEqual(corpus._resolve_record_modality({}, None, seed), "person_centered_rogers")
        with self.assertRaisesRegex(RuntimeError, "No authoritative modality"):
            corpus._resolve_record_modality(None, None, {})

    def test_durable_complete_record_survives_postprocessing_error(self):
        conversation = {"schema_version": "2.0.0", "sessions": [{"turns": [
            {"turn_id": "t1", "participant_id": "client"},
            {"turn_id": "t2", "participant_id": "therapist"},
        ]}]}
        annotation = {"turn_annotations": [
            {"turn_id": "t1", "participant_id": "client"},
            {"turn_id": "t2", "participant_id": "therapist"},
        ], "participant_state_updates": [
            {"participant_id": "client"}, {"participant_id": "therapist"}
        ]}
        self.assertTrue(corpus._has_durable_complete_record(
            {"modality": "cbt_beck"}, conversation, annotation))
        self.assertFalse(corpus._has_durable_complete_record(
            {"modality": "cbt_beck"}, conversation, None))

    def test_resume_existing_bilingual_modality_records_without_rewriting_dialogue(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            seeds = [
                {"seed_id": "seed-cbt", "modality_relevance": ["cbt_beck"],
                 "source_refs": ["beck_book.pdf:p1"], "typical_thoughts_or_feelings": ["worry"]},
                {"seed_id": "seed-pct", "modality_relevance": ["person_centered_rogers"],
                 "source_refs": ["rogers_book.pdf:p1"], "typical_thoughts_or_feelings": ["uncertainty"]},
            ]
            (out / "scenario_seeds.json").write_text(json.dumps(seeds), encoding="utf-8")
            blueprints, conversations, annotations, parts = [], [], [], []
            assignments = [
                ("case_00000001_en", "English", "cbt_beck", "beck_book.pdf:p1"),
                ("case_00000002_zh", "Simplified Chinese", "person_centered_rogers", "rogers_book.pdf:p1"),
            ]
            for record_id, language, modality, source in assignments:
                blueprints.append({
                    "record_id": record_id, "schema_version": "2.0.0", "language": language,
                    "modality": modality, "source_refs": [source], "blueprint": {
                        "title": "fictional case", "presenting_problem": "worry",
                        "beliefs": ["belief one", "belief two"], "emotions": ["worry"],
                        "therapy_frame": "source grounded", "client": {
                            "pseudonym": "A", "age": 30, "occupation_or_role": "student",
                            "cultural_and_family_context": "context", "relevant_history": ["history"],
                            "strengths_and_supports": ["support"],
                        },
                    },
                })
                session_rows, participant_ids, all_turn_annotations, all_updates = [], set(), [], []
                for session_no in range(1, 4):
                    session_id = f"{record_id}::session_{session_no:03d}"
                    turns = []
                    for turn_no in range(1, 9):
                        role = "client" if turn_no % 2 else "therapist"
                        participant_id = f"{record_id}::participant::{role}"
                        participant_ids.add(participant_id)
                        turns.append({"session_id": session_id,
                                      "turn_id": f"{session_id}::turn_{turn_no:03d}",
                                      "participant_id": participant_id,
                                      "speaker": role, "text": "dialogue turn"})
                    session_rows.append({"session_id": session_id, "session_number": session_no,
                                         "goal": "explore", "turns": turns})
                    turn_annotations = [{"turn_id": t["turn_id"], "participant_id": t["participant_id"]}
                                         for t in turns]
                    updates = [{"participant_id": pid, "beliefs": [], "emotional_state": "uncertain",
                                "behavioral_intentions": [], "knowledge_changes": [], "evidence_refs": [],
                                "contradictions": [], "uncertainty": "not stated"}
                               for pid in sorted({t["participant_id"] for t in turns})]
                    part_id = f"{record_id}::session_{session_no:03d}"
                    parts.append({"part_id": part_id, "record_id": record_id,
                                  "session_number": session_no, "turn_annotations": turn_annotations,
                                  "participant_state_updates": updates})
                    all_turn_annotations.extend(turn_annotations)
                    all_updates = updates
                conversations.append({
                    "record_id": record_id, "schema_version": "2.0.0", "language": language,
                    "modality": modality, "source_refs": [source], "sessions": session_rows,
                    "glucose_scenario": {"primary_glucose_topic": "monitoring_anxiety",
                                         "medical_safety_constraints": ["no medical advice"]},
                    "participants": [{"participant_id": pid, "role": pid.rsplit("::", 1)[-1],
                                      "display_name": pid.rsplit("::", 1)[-1].title()}
                                     for pid in sorted(participant_ids)],
                })
                annotations.append({"record_id": record_id, "schema_version": "2.0.0",
                                     "language": language, "turn_annotations": all_turn_annotations,
                                     "participant_state_updates": all_updates, "source_refs": [source]})
            for filename, rows in (("scenario_blueprints.jsonl", blueprints),
                                   ("conversations.jsonl", conversations),
                                   ("conversation_annotations.jsonl", annotations),
                                   ("annotation_parts.jsonl", parts)):
                (out / filename).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            before_lines = (out / "conversations.jsonl").read_text(encoding="utf-8").splitlines()
            with patch.dict(os.environ, {
                "LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "test",
                "CORPUS_RUN_MODE": "resume", "CORPUS_BLUEPRINT_PROVIDER": "ollama",
                "CORPUS_BLUEPRINT_MODEL": "test", "CORPUS_DIALOGUE_PROVIDER": "ollama",
                "CORPUS_DIALOGUE_MODEL": "test", "CORPUS_ANNOTATION_PROVIDER": "ollama",
                "CORPUS_ANNOTATION_MODEL": "test",
            }):
                corpus.generate_corpus(out, {"provider": "ollama", "ollama_model": "test"},
                                       2, 1, ["English", "Simplified Chinese"])
            after_lines = (out / "conversations.jsonl").read_text(encoding="utf-8").splitlines()
            latest = corpus._index_rows(corpus._read_jsonl(out / "conversations.jsonl"))
            failures = corpus._read_jsonl(out / "corpus_record_failures.jsonl")
            latest_status = corpus._index_rows(corpus._read_jsonl(out / "corpus_record_status.jsonl"))
        self.assertEqual(before_lines, after_lines)
        self.assertEqual(len(latest), 2)
        self.assertFalse(failures)
        self.assertEqual({row["modality"] for row in latest.values()},
                         {"cbt_beck", "person_centered_rogers"})
        self.assertEqual({row["language"] for row in latest.values()},
                         {"English", "Simplified Chinese"})
        self.assertEqual({row["record_status"] for row in latest_status.values()}, {"complete"})

    def test_interrupted_jsonl_tail_recovers_without_duplicate_record_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "conversations.jsonl"
            path.write_bytes(b'{"record_id":"case_1"}\n{"record_id":"case_2"')
            rows = corpus._read_jsonl(path)
            self.assertEqual([row["record_id"] for row in rows], ["case_1"])
            corpus._append(path, {"record_id": "case_2"})
            latest = corpus._index_rows(corpus._read_jsonl(path))
        self.assertEqual(set(latest), {"case_1", "case_2"})
        self.assertEqual(len(latest), 2)

    def test_gemini_server_errors_get_exponential_jitter_backoff(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(corpus.random, "uniform", return_value=0):
            delay = corpus._handle_provider_error(
                RuntimeError("503 UNAVAILABLE"), {"quota_backoff_base": 2, "quota_backoff_max": 10},
                Path(temp), "gemini", "test", 3)
        self.assertEqual(delay, 8)

    def test_503_request_recovers_after_transient_error(self):
        prompts = []
        def fake_call(prompt, *_args):
            prompts.append(prompt)
            if len(prompts) == 1:
                raise RuntimeError("503 UNAVAILABLE")
            return {"ok": True}, '{"ok": true}'
        cfg = {"provider": "ollama", "ollama_model": "test", "corpus_retries": 2,
               "quota_backoff_base": 0.1}
        with tempfile.TemporaryDirectory() as temp, patch.object(corpus, "_call_model", side_effect=fake_call), \
                patch.object(corpus.time, "sleep", return_value=None), \
                patch.object(corpus.random, "uniform", return_value=0):
            result = corpus._request("base", cfg, {}, "case blueprint", Path(temp), NoWaitScheduler())
        self.assertEqual(result, {"ok": True})
        self.assertEqual(len(prompts), 2)

    def test_repeated_invalid_json_is_bounded_and_preserved(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
                corpus, "_call_model", side_effect=corpus.ModelJSONError("invalid", "{")), \
                patch.object(corpus.time, "sleep", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "after 2 attempts"):
                corpus._request("base", {"provider": "ollama", "ollama_model": "test",
                                          "corpus_retries": 2}, {}, "case blueprint",
                               Path(temp), NoWaitScheduler())
            rows = (Path(temp) / "corpus_response_history.jsonl").read_text().splitlines() \
                if (Path(temp) / "corpus_response_history.jsonl").exists() else []
            raw_failures = list((Path(temp) / "corpus_failures").glob("*.json"))
        # Parse failures occur before a response object can be recorded, but each raw
        # payload remains available through the failure archive.
        self.assertEqual(len(rows), 0)
        self.assertEqual(len(raw_failures), 2)

    def test_rate_limit_uses_retry_after(self):
        class Response:
            headers = {"Retry-After": "42"}
        error = RuntimeError("429 too many requests")
        error.response = Response()
        with tempfile.TemporaryDirectory() as temp, patch.object(corpus.random, "uniform", return_value=0):
            delay = corpus._handle_provider_error(error, {"rate_limit_backoff_base": 3},
                                                  Path(temp), "gemini", "test", 1)
        self.assertEqual(delay, 42)

    def test_missing_state_update_is_repaired_with_targeted_prompt(self):
        bad, good = _annotation(["client"]), _annotation(["client", "therapist"])
        prompts = []

        def fake_call(prompt, *_args):
            prompts.append(prompt)
            response = bad if len(prompts) == 1 else good
            return response, json.dumps(response)

        validator = lambda result: corpus._session_participant_coverage_error(
            result, {"turns": [{"participant_id": "client"}, {"participant_id": "therapist"}]}) or True
        with tempfile.TemporaryDirectory() as temp, patch.object(corpus, "_call_model", side_effect=fake_call), \
                patch.object(corpus.time, "sleep", return_value=None):
            result = corpus._request("base", {"provider": "ollama", "ollama_model": "test",
                                               "corpus_retries": 2}, {}, "case session 1 annotations",
                                    Path(temp), NoWaitScheduler(), validator)
            self.assertEqual(result, good)
            history = [json.loads(line) for line in (Path(temp) / "corpus_repair_history.jsonl").read_text().splitlines()]
            responses = [json.loads(line) for line in (Path(temp) / "corpus_response_history.jsonl").read_text().splitlines()]
        self.assertEqual(len(prompts), 2)
        self.assertIn("missing=['therapist']", prompts[1])
        self.assertIn("repair attempt 1", prompts[1])
        self.assertEqual(len(history), 1)
        self.assertEqual(len(responses), 2)

    def test_exhausted_validation_retries_preserve_raw_and_raise(self):
        bad = _annotation(["client"])
        validator = lambda result: corpus._session_participant_coverage_error(
            result, {"turns": [{"participant_id": "client"}, {"participant_id": "therapist"}]}) or True
        with tempfile.TemporaryDirectory() as temp, patch.object(
                corpus, "_call_model", return_value=(bad, json.dumps(bad))), \
                patch.object(corpus.time, "sleep", return_value=None):
            with self.assertRaises(RuntimeError):
                corpus._request("base", {"provider": "ollama", "ollama_model": "test",
                                          "corpus_retries": 2}, {}, "case session 1 annotations",
                               Path(temp), NoWaitScheduler(), validator)
            response_rows = (Path(temp) / "corpus_response_history.jsonl").read_text().splitlines()
            failure_files = list((Path(temp) / "corpus_failures").glob("*.json"))
        self.assertEqual(len(response_rows), 2)
        self.assertEqual(len(failure_files), 2)

    def test_modality_plan_requires_real_sources_and_preserves_completed_assignments(self):
        seeds = [
            {"seed_id": "c", "modality_relevance": ["cbt_beck"], "source_refs": ["beck.pdf:x"]},
            {"seed_id": "r", "modality_relevance": ["person_centered_rogers"], "source_refs": ["rogers.pdf:x"]},
        ]
        existing = [{"record_id": "case_00000001_en", "language": "English", "modality": "cbt_beck"}]
        plan = corpus._modality_seed_plan(seeds, 4, ["English", "Simplified Chinese"], existing)
        self.assertEqual((plan[0]["modality_relevance"])[0], "cbt_beck")
        self.assertEqual({(s["modality_relevance"])[0] for s in plan},
                         {"cbt_beck", "person_centered_rogers"})
        with self.assertRaisesRegex(RuntimeError, "No CBT fallback"):
            corpus._modality_seed_plan(seeds[:1], 4, ["English", "Simplified Chinese"], [])

    def test_source_book_tag_overrides_extractor_modality_drift(self):
        result = ChunkExtraction(scenario_seeds=[ScenarioSeed(
            seed_id="s", title="seed", situation_summary="situation", presenting_problem="problem",
            initial_anxiety_estimate=5, modality_relevance=["cbt_beck"],
        )])
        normalized = normalize_extraction(result, {
            "chunk_id": "chunk", "book": "rogers_pct", "language": "en",
            "book_file": "rogers_book.pdf", "page": 1,
        })
        self.assertEqual(normalized.scenario_seeds[0].modality_relevance,
                         ["person_centered_rogers"])

    def test_failed_record_status_does_not_change_completed_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            corpus._record_status(run_dir, "case_1", "cbt_beck", "English", True, True,
                                  [{}, {}], {"case_1::session_001": {}}, False,
                                  "session 2 annotations exhausted")
            row = json.loads((run_dir / "corpus_record_status.jsonl").read_text().splitlines()[0])
        self.assertEqual(row["blueprint"], "complete")
        self.assertEqual(row["dialogue"], "complete")
        self.assertEqual(row["session_annotations"]["case_1::session_001"], "complete")
        self.assertEqual(row["session_annotations"]["case_1::session_002"], "failed")
        self.assertEqual(row["final_validation"], "pending")

    def test_recovery_uses_existing_run_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "corpus_runs" / "saved"
            run_dir.mkdir(parents=True)
            (run_dir / "corpus_run_manifest.json").write_text(json.dumps({
                "target_count": 8, "languages": ["English", "Simplified Chinese"]
            }))
            with patch.object(corpus, "generate_corpus", return_value="resumed") as generate:
                result = corpus.recover_corpus(Path(temp), {}, 3)
        self.assertEqual(result, "resumed")
        self.assertEqual(generate.call_args.kwargs["_run_dir"], run_dir)
        self.assertEqual(generate.call_args.args[2:5], (8, 3, ["English", "Simplified Chinese"]))


if __name__ == "__main__":
    unittest.main()
