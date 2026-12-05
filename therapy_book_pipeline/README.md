# Bilingual CBT / Person-Centered Therapy Book Pipeline

A local Python pipeline for processing your own PDF, scanned PDF, EPUB, TXT, and Markdown book files and creating:
- `strategies.json`
- `scenario_seeds.json`
- `scenarios.json`
- `anxiety_rubric.json`
- traceable intermediate extraction files

It is designed for Judith Beck's CBT material and Carl Rogers' person-centered/client-centered therapy material, but it can process other books too.

## Important limitations and research safeguards

1. OCR quality depends on scan quality and installed Tesseract language packs. Chinese OCR requires `chi_sim` and/or `chi_tra`; English requires `eng`.
2. The pipeline detects text-based versus image-based PDF pages automatically. `OCR_MODE=always` forces OCR; `OCR_MODE=auto` OCRs pages with very little embedded text.
3. LLM extraction is a candidate-generation step, not clinical validation. Review results before using them in research, training, or a counselling system.
4. Book examples are paraphrased into compact metadata. The extractor is instructed not to copy long copyrighted passages or dialogue.
5. English and Chinese editions may be translations of the same content. The pipeline retains language and source file metadata, but cross-language semantic deduplication/linking requires human review or a separate bilingual embedding stage.
6. The anxiety rubric is a project-defined observational rubric, not a validated psychometric instrument and not a rubric authored by Beck or Rogers.
7. Synthetic scenario expansions are explicitly marked `is_synthetic: true`; they must never be represented as cases from the books.
8. Do not use this pipeline to make autonomous clinical decisions. A high distress score should trigger appropriate human review and safety procedures.

## 1. Install prerequisites

### Python

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Tesseract OCR

Install Tesseract separately; `pip install pytesseract` does not install the OCR engine.

- Windows: install a Tesseract OCR Windows distribution and add its install folder to PATH.
- macOS: `brew install tesseract tesseract-lang`
- Ubuntu/Debian: `sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-chi-sim tesseract-ocr-chi-tra`

Check the installation:

```bash
tesseract --version
tesseract --list-langs
```

The language list should include the languages you intend to use: `eng`, `chi_sim`, `chi_tra`.

If Tesseract is not on PATH, set `TESSERACT_CMD` in `.env` to the full executable path, for example:

```text
TESSERACT_CMD=C:\\Program Files\\Tesseract-OCR\\tesseract.exe
```

## 2. Add your books

Create a `books` folder beside `main.py`. Put the books there, optionally in subfolders:

```text
books/
  beck/
    Beck_Cognitive_Behavior_Therapy_English.pdf
    Beck_Cognitive_Behavior_Therapy_Chinese.pdf
  rogers/
    Rogers_Client_Centered_Therapy_English.pdf
    Rogers_Client_Centered_Therapy_Chinese_scanned.pdf
```

Supported: `.pdf`, `.epub`, `.txt`, `.md`.

The file name is used to assign a default book tag. Include `beck`, `cognitive`, or `cbt` in Beck filenames; include `rogers`, `client_centered`, `client-centred`, or `person_centered` in Rogers filenames. Unknown files receive a tag based on their filename.

## 3. Configure the LLM

Copy `.env.example` to `.env`.

Generation and extraction use the provider selected by `LLM_PROVIDER`. Supported
choices include Gemini, Ollama, OpenAI, and configured OpenAI-compatible services
(including OpenRouter, NVIDIA NIM, Groq, Together, Fireworks, DeepSeek, Mistral,
Cerebras, xAI, Hugging Face, and a custom endpoint). Configure the matching model,
credentials, and base URL in `.env`; do not commit `.env`.

### Gemini API

```text
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Gemini access requires a Google AI API key and is subject to your account's quotas.

### OpenAI API

Set:

```text
LLM_PROVIDER=openai
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-4.1-mini
```

API usage is billed separately from a ChatGPT subscription.

### Ollama local model

Install Ollama, pull a model capable of handling your languages and structured JSON, then set:

```bash
ollama pull qwen2.5:14b
```

In `.env`:

```text
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:14b
```

For Chinese and English, choose a model with good bilingual ability and enough context window for your chunk size. Local extraction quality may differ from hosted models.

## 4. Run the pipeline

Run each stage separately first:

```bash
python main.py ingest
python main.py extract
python main.py build --variants-per-seed 3
python main.py validate
```

Or run everything:

```bash
python main.py all
```

For a quick test, set `MAX_CHUNKS_PER_RUN=5` in `.env` and run `extract`. Set it back to `0` for all chunks.

## 4A. Generate a scalable bilingual conversation corpus

After extraction/build has produced `scenario_seeds.json`, run:

```bash
python main.py generate --count 1000 --batch-size 5
python main.py validate-corpus
python main.py audit-corpus
```

The pipeline is organized into five stages:

1. **Book knowledge:** `ingest`, `extract`, and `build` create traceable therapy strategies and scenario seeds from your books.
2. **Scenario blueprint:** each seed is expanded into a fictional client profile, history, presenting problem, beliefs, and emotions.
3. **Conversation:** the blueprint becomes an original, multi-session counselling dialogue. Record lengths rotate across short, medium, and long profiles.
4. **Inference annotation:** every session receives turn-level interpretations and evidence plus participant-state updates. Hypotheses are recorded as unverified; they are not asserted facts.
5. **Validation and audit:** structural checks and a descriptive coverage report are produced by the commands above.

The count is the desired record ID range, not a single API batch or an increment. English and Simplified Chinese alternate by default; `--languages English Simplified Chinese` selects the language pool/order. Resume checkpoints are written after each blueprint, conversation, and annotated session. A rerun continues missing stages and retains completed ones. Older conversations are upgraded append-only with stable session, turn, and participant IDs. Complete ordered annotation checkpoints that use local numeric or `t1`…`tN` turn labels are remapped to those stable IDs by position; partial, duplicated, or reordered annotations are rejected. Invalid annotation checkpoints are not treated as complete, so reruns can repair them without deleting earlier rows. Quota failures retry with backoff and may create a provider/model-specific cooldown. `--batch-size` groups progress and caps how many records are queued per group; it does not reduce API calls. `CORPUS_MAX_CONCURRENCY` sets the maximum concurrent records (default 1). Provider-aware pacing is shared per provider/model within this process, and JSONL appends are locked and fsynced. Sessions within one record run in order so each annotation can use prior participant state. Concurrency is opt-in and may hit provider quotas. A typical record needs two creation calls plus one annotation call per session (usually 3–6 sessions), or about 5–8 calls before retries. Source references link to the seed; the generated clients/dialogue are synthetic and are not examples copied from the books.

Participant-state coverage is strict: participant IDs on session dialogue turns are authoritative, and every ID must occur exactly once in the updates. Missing, unexpected, or duplicate IDs trigger a targeted repair. Unsupported states must remain empty or explicitly uncertain. A record failure is recorded without stopping later records; successful stage/session checkpoints are retained, and final annotations are merged only when every session is complete. `corpus_record_status.jsonl`, `corpus_record_failures.jsonl`, `corpus_response_history.jsonl`, and `corpus_repair_history.jsonl` hold stage status, failure reasons, raw outputs, and repair attempts. Run `python main.py recover-corpus` to resume the latest run from its manifest.

Generation defaults to a 50:50 modality allocation, balanced separately for English and Simplified Chinese. To configure different proportions, set `CORPUS_MODALITY_WEIGHTS` to JSON, for example `{"cbt_beck":0.6,"person_centered_rogers":0.4}`. If a requested modality has no source-grounded seeds, generation stops with an actionable message; it never silently substitutes CBT for Rogers. The source book tag is authoritative when extraction records a seed's modality. If you previously extracted only a small chunk prefix, set `MAX_CHUNKS_PER_RUN=0`, rerun `python main.py extract`, then rerun `python main.py build` to add the remaining Rogers seeds. `audit-corpus` also writes `corpus_modality_report.json` with modality and language counts and source-reference usage. Existing record modality assignments are retained on resume.

Optional stage routing is configured with `CORPUS_BLUEPRINT_PROVIDER` / `CORPUS_BLUEPRINT_MODEL`, `CORPUS_DIALOGUE_PROVIDER` / `CORPUS_DIALOGUE_MODEL`, and `CORPUS_ANNOTATION_PROVIDER` / `CORPUS_ANNOTATION_MODEL`. Blank values inherit `LLM_PROVIDER` and its model. This allows different models/providers by stage, provided credentials and rate limits are configured for each. Actual routes are recorded in `corpus_run_manifest.json`, stage checkpoint rows, and request metrics.

Outputs: `scenario_blueprints.jsonl`, `conversations.jsonl`, `annotation_parts.jsonl`, `conversation_annotations.jsonl`, `inference_ledger.jsonl`, `participant_state_ledger.jsonl`, and `generation_metrics.jsonl`. `validate-corpus` checks stage shape and coverage, source references, modality agreement, exact turn/participant links, glucose extension structure, and inference/state ledger references/status. Seed planning allocates by configured modality and language proportions; it requires source-grounded seeds for each requested modality.

The glucose topic taxonomy can be extended with a JSON array of topic strings in `output/glucose_scenario_taxonomy.json`; see `output_example/glucose_scenario_taxonomy.example.json`. Scenario glucose data is explicitly fictional and carries no clinical reading, interpretation, threshold, diagnosis, or treatment advice. `output/glucose_knowledge.json` is an optional medical context registry. Only `verified` entries with source, date, verifier, population, and limitations are sent to generation. Start from `output_example/glucose_knowledge.example.json`; a qualified curator must check each claim and citation before marking it verified. The dialogue numeric-unit guard catches common explicit glucose units; it is a narrow automated check, not a complete safety or medical review. Have qualified reviewers assess generated material before research or model training.

`generation_metrics.jsonl` records request latency, scheduler wait, retry outcome, provider/model, and rough token estimates. Token counts are estimated from character length unless a provider supplies integrated usage; they are not billing totals. `inference_ledger.jsonl` appends hypothesis revisions across sessions. `participant_state_ledger.jsonl` keeps per-participant belief, emotion, intention, knowledge, evidence, contradiction, and uncertainty snapshots with revision history. Each session prompt receives the prior state for that record. Provider-native batch APIs are not implemented; configured providers use the standard request path. Concurrency/checkpoint locks are process-local, so do not run multiple generation processes against the same output directory concurrently.

`audit-corpus` writes `corpus_quality_report.json` with language, modality, glucose-topic, source-reference and session-count distributions, exact duplicate count, and annotation coverage. This report is descriptive QA only; it does not establish clinical correctness, modality fidelity, realism, or therapeutic quality.

### Resume, isolated runs, and migration

The default `CORPUS_RUN_MODE=resume` writes/resumes in `OUTPUT_DIR`. `--count` describes the planned record ID range; increasing it extends a run. Lowering it does not delete higher-numbered checkpoints already present. To start an isolated run, set `CORPUS_RUN_MODE=new` and a unique `CORPUS_RUN_ID`; files go to `OUTPUT_DIR/corpus_runs/<run-id>/`. Validate/audit that run directory directly by calling the Python functions, or temporarily point `OUTPUT_DIR` at the run directory before using CLI validation.

Legacy JSONL files can be copied with stable session/turn/participant IDs into a separate, empty folder. This does not edit the originals:

```bash
python main.py migrate-corpus --destination output/migrated_legacy
```

Migration adds IDs and version metadata; it does not regenerate content, add missing annotations, or certify old records as schema-v2/clinically valid.

## 5. OCR settings

In `.env`:

```text
OCR_MODE=auto
OCR_MIN_TEXT_CHARS=80
PROGRESS_EVERY_PAGES=1
OCR_RENDER_SCALE=2
OCR_PAGE_TIMEOUT=300
OCR_LANGUAGES=eng+chi_sim+chi_tra
```

- `auto`: use embedded text when present; OCR pages with fewer than the threshold number of characters.
- `always`: OCR every PDF page. Useful for image PDFs with a bad hidden OCR text layer.
- `never`: never OCR; only use embedded text.

Ingestion prints a live line for each page by default, including whether it
used embedded text or OCR, elapsed time, and a moving ETA. `OCR_RENDER_SCALE=2`
is the higher-quality default; reduce it to `1.5` for a faster first pass.
`OCR_PAGE_TIMEOUT=300` ensures that an individual problematic page is reported
and skipped after five minutes while the remaining book continues. To reduce
terminal output, use `PROGRESS_EVERY_PAGES=10`.

For a book entirely in Simplified Chinese, `OCR_LANGUAGES=chi_sim`; for Traditional Chinese, `OCR_LANGUAGES=chi_tra`; for mixed Chinese and English, use `eng+chi_sim+chi_tra`. More languages can slow OCR.

## 6. Output files

| File | Purpose |
|---|---|
| `book_chunks.jsonl` | Page-aware chunks, language, file, and OCR/text extraction method |
| `strategies_raw.json` | Unmerged LLM-extracted strategies |
| `scenario_seeds.json` | Book-grounded scenario candidates |
| `extraction_failures.json` | Chunks that failed extraction |
| `strategies.json` | Deduplicated strategy catalogue |
| `scenarios.json` | Synthetic scenario variants linked to source seeds |
| `anxiety_rubric.json` | Project-defined 1–10 observational rubric |

Every extracted item should retain `source_refs` so you can trace it back to a source file, page range, and chunk.

## 7. Recommended quality-control workflow

- Inspect a sample of chunks from every book and language before running the entire collection.
- Review `extraction_failures.json`; rerun failed chunks after fixing the underlying issue.
- Check that Chinese chunks are actually Chinese and not garbled OCR.
- Compare a sample of extracted strategies against their cited source pages.
- Merge translated equivalents only after confirming that they are conceptually equivalent.
- Keep source-grounded seeds separate from synthetic expansions.
- Have a qualified mental-health professional review any clinical content before deployment.

## Troubleshooting

**`TesseractNotFoundError`**: install the Tesseract application and configure PATH or `TESSERACT_CMD`.

**Missing `chi_sim` / `chi_tra`**: install the relevant Tesseract language data. The Python package alone is insufficient.

**OCR is garbled**: use a higher-quality scan, rotate/deskew pages, use the correct Chinese language pack, or OCR one language at a time.

**OpenAI authentication error**: check `OPENAI_API_KEY`. ChatGPT Plus/Free access does not include API credits.

**Ollama connection error**: ensure the Ollama service is running and the model is pulled.

**Very large books**: `MAX_CHUNKS_PER_RUN` limits an extraction pass to the first N chunks; the extraction checkpoint tracks completed chunks. Set it back to `0` to process all chunks and resume through the remaining book material.

**Ingest appears stuck after the PyMuPDF warning**: that warning is unrelated
to the stall. Scanned PDFs can require OCR on every page, and using
`eng+chi_sim+chi_tra` at 2× rendering can take minutes per page. Update to the
latest code and rerun; the terminal will show the active page and ETA. For a
faster trial set `OCR_RENDER_SCALE=1.5`, or set `OCR_MODE=never` to verify the
embedded-text path (scanned pages will be omitted in that mode).
