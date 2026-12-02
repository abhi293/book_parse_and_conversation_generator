from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
from datetime import date

OUT = Path(r'D:\TherapyResearch\therapy_book_pipeline\Therapy_Book_Pipeline_Architecture_Report.docx')
doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(.72); sec.bottom_margin = Inches(.7)
sec.left_margin = Inches(.78); sec.right_margin = Inches(.78)

styles = doc.styles
styles['Normal'].font.name = 'Aptos'; styles['Normal'].font.size = Pt(10)
styles['Normal'].font.color.rgb = RGBColor(35, 43, 52)
styles['Normal'].paragraph_format.space_after = Pt(6)
for sname, size in [('Title', 28), ('Heading 1', 19), ('Heading 2', 13), ('Heading 3', 11)]:
    s = styles[sname]; s.font.name = 'Aptos Display'; s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = RGBColor(0,0,0)
    s.paragraph_format.space_before = Pt(14 if sname != 'Title' else 0); s.paragraph_format.space_after = Pt(6)

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tcPr.append(shd)
def table(headers, rows, widths=None):
    t=doc.add_table(rows=1, cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style='Table Grid'
    t.autofit=False
    borders=OxmlElement('w:tblBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        item=OxmlElement(f'w:{edge}'); item.set(qn('w:val'),'single'); item.set(qn('w:sz'),'4'); item.set(qn('w:color'),'D9D9D9'); borders.append(item)
    t._tbl.tblPr.append(borders)
    header_props=t.rows[0]._tr.get_or_add_trPr(); repeat=OxmlElement('w:tblHeader'); repeat.set(qn('w:val'),'true'); header_props.append(repeat)
    for i,h in enumerate(headers):
        c=t.rows[0].cells[i]; c.text=h; shade(c,'17365D')
        c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for r in c.paragraphs[0].runs: r.font.bold=True; r.font.color.rgb=RGBColor(255,255,255); r.font.size=Pt(9)
    for row in rows:
        cells=t.add_row().cells
        for i,val in enumerate(row):
            cells[i].text=str(val); cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if len(t.rows)%2==0: shade(cells[i],'EDF2F7')
            for p in cells[i].paragraphs:
                p.paragraph_format.space_after=Pt(3)
                for run in p.runs: run.font.size=Pt(8.5)
    for row in t.rows:
        for cell in row.cells:
            margins=OxmlElement('w:tcMar')
            for edge,value in (('top','100'),('start','110'),('bottom','100'),('end','110')):
                margin=OxmlElement(f'w:{edge}'); margin.set(qn('w:w'),value); margin.set(qn('w:type'),'dxa'); margins.append(margin)
            cell._tc.get_or_add_tcPr().append(margins)
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    doc.add_paragraph()
    return t
def para(text='', style=None): doc.add_paragraph(text, style=style)
def bullets(items):
    for x in items: doc.add_paragraph(x, style='List Bullet')
def numbered(items):
    for x in items: doc.add_paragraph(x, style='List Number')
def code(text):
    p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.18); p.paragraph_format.space_after=Pt(2)
    r=p.add_run(text); r.font.name='Cascadia Code'; r.font.size=Pt(9); r.font.color.rgb=RGBColor(31,78,121)

# Cover
p=doc.add_paragraph(style='Title'); p.add_run('Therapy Book Pipeline Architecture')
p=doc.add_paragraph(); r=p.add_run('Architecture and operating guide'); r.bold=True; r.font.size=Pt(15); r.font.color.rgb=RGBColor(0,0,0)
para('Detailed guide to the CBT and person-centered source pipeline and the glucose-focused bilingual counselling corpus built from its therapy seeds.')
para(f'Prepared {date.today():%d %B %Y} | Project: therapy_book_pipeline')
doc.add_paragraph()
doc.add_heading('Executive overview', 1)
para('This report describes the current implementation. It processes user-provided CBT and person-centered therapy books, extracts source-linked strategy and scenario seeds, and expands those seeds into fictional, bilingual counselling conversations centered on glucose-related concerns. The model creates client histories, multiple sessions, therapist-client dialogue, and full turn-level inference annotations. The conversation is synthetic: a source reference traces its therapy concepts to a seed, but does not claim that every invented detail appears in the book.')
para('The system has two connected paths. The knowledge path ingests books, extracts candidate strategies and seeds, and builds catalogues. The corpus path assigns a glucose topic, generates a fictional blueprint and dialogue, tracks participant state across sessions, records competing hypotheses in an inference ledger, and validates corpus structure. Checkpoints support resume after interruption; provider/model routing, quota-aware pacing, and bounded record concurrency support larger runs.')
table(['Stage','Input','Output / purpose'],[
('1. Ingest','PDF, EPUB, TXT, MD in books/','Page-aware text chunks with source metadata'),
('2. Extract','Chunks + configured provider','Candidate strategies and scenario seeds with source_refs'),
('3. Build','Strategies and seeds','Deduplicated catalogues and earlier scenario/rubric outputs'),
('4. Blueprint','Seed + glucose topic + language','Fictional client profile with glucose-centred concerns'),
('5. Dialogue','Blueprint + modality + safety constraints','Three to six sessions with client, therapist, and optional caregiver turns'),
('6. Annotate','Each session + previous participant state','Turn hypotheses, evidence, decisions, state updates, and summaries'),
('7. Validate and audit','Append-only corpus checkpoints','Structural validation plus descriptive coverage report')],[1.0,2.2,3.6])

doc.add_heading('1. Project layout',1)
table(['Path','Role'],[
('main.py','Command-line entry point for ingest, extract, build, validation, generation, audit, and migration.'),
('therapy_pipeline/config.py','Loads environment settings from .env and exposes paths, provider/model, OCR, chunking, and request parameters.'),
('therapy_pipeline/ingest.py','Reads PDF/EPUB/TXT/MD, performs optional PDF OCR, identifies language, creates page-aware chunks and writes JSONL.'),
('therapy_pipeline/extract.py','Calls selected LLM, parses and validates extraction JSON, retries failures, saves extraction checkpoint and outputs.'),
('therapy_pipeline/models.py','Pydantic schemas for strategy, scenario seed, and chunk extraction.'),
('therapy_pipeline/build.py','Deduplicates strategies, expands existing seed scenarios, creates anxiety rubric.'),
('therapy_pipeline/validate.py','Checks generated strategy/scenario/rubric files.'),
('therapy_pipeline/corpus.py','Stage-specific provider/model routing, quota scheduler, generation prompts, checkpoints, legacy identity repair, validation, and audit.'),
('therapy_pipeline/glucose_domain.py','Glucose topic taxonomy, deterministic scenario metadata, and source-verified knowledge registry loader.'),
('therapy_pipeline/inference_ledger.py','Append-only hypothesis revisions and longitudinal participant-state snapshots.'),
('therapy_pipeline/migration.py','Non-destructive copy of legacy corpus files with stable IDs.'),
('books/','User-provided source books. Files are not modified.'),
('output/','Chunks, extraction/build artifacts, corpus checkpoints, failures, and run manifest.')],[2.05,4.75])

doc.add_heading('2. End-to-end data flow',1)
doc.add_heading('2.1 Ingestion',2)
para('The ingest command recursively finds supported files under INPUT_DIR (default ./books). PDF pages use embedded text unless OCR_MODE=always or OCR_MODE=auto detects fewer than OCR_MIN_TEXT_CHARS characters. OCR uses Tesseract and the configured language packs. Each retained page/chapter is tagged with a filename-derived book tag, source filename, page/chapter location, detected language, extraction method, and text. make_chunks adds a source marker, applies CHUNK_CHARS and CHUNK_OVERLAP, computes a stable short chunk ID, and writes output/book_chunks.jsonl.')
code('python main.py ingest')
para('The current implementation reports per-file and per-page progress, elapsed time, and a moving ETA during PDF processing. OCR page timeout and render scale are configurable. Text files and EPUB chapters are read as one row per file/chapter before chunking.')
doc.add_heading('2.2 Knowledge extraction',2)
para('extract reads the chunk JSONL and sends each chunk to the provider selected by LLM_PROVIDER. The provider adapter builds a structured request containing the excerpt and source reference. Model output is parsed as JSON and validated against Pydantic models. Extracted strategies and scenario seeds receive stable IDs and source_refs, and chunk-level checkpointing supports restart. Failures are recorded separately for diagnosis.')
code('python main.py extract')
para('The intended result is candidate knowledge for human review, not clinical truth. The source reference is a filename/page range/chunk identifier. The model may paraphrase and summarize, but should not reproduce long copyrighted passages.')
doc.add_heading('2.3 Build',2)
para('build deduplicates strategies with fuzzy name matching within modality, merges source references and supporting descriptions, expands scenario seeds into clearly synthetic scenario variants, and writes the project-defined anxiety rubric. This older scenario expansion is distinct from the later counselling dialogue corpus.')
code('python main.py build --variants-per-seed 3')

doc.add_heading('3. Glucose Focused Synthetic Counselling Corpus',1)
para('The generate command does not re-parse books. It reads scenario_seeds.json produced by the earlier pipeline and uses each seed as a high-level therapy concept anchor. Each planned record receives a deterministic glucose topic and one of the requested languages. By default, records alternate between English and Simplified Chinese. Both languages are generated independently; they are not aligned translations of one bilingual case.')
doc.add_heading('3.1 Glucose scenario metadata',2)
para('glucose_domain.py assigns a primary topic from a built-in taxonomy: monitoring anxiety, fear of readings, glucose variability concerns, uncertainty about trends, monitoring avoidance, routine difficulty, food-related beliefs, diabetes-related distress, family disagreement, caregiver concern, conflicting interpretations, measurement uncertainty, and continuous-monitoring data overload. A custom JSON topic list extends this taxonomy without removing built-in topics.')
para('Each scenario extension records synthetic status, therapy seed references, patient beliefs drawn from the seed, currently available evidence, missing medical information, measurement_records (empty by default), and explicit safety constraints. The extension organizes scenario variety; it does not supply medical thresholds or make clinical recommendations.')
doc.add_heading('3.2 Stage A Client Blueprint',2)
para('The blueprint request combines the therapy seed, glucose scenario assignment, language, and any eligible verified medical knowledge. It asks for a pseudonym, age, role, cultural and family context, relevant history, strengths and supports, a presenting problem, multiple beliefs and emotions, and a therapy frame. The prompt keeps glucose central while prohibiting diagnoses, interpretation of readings, treatment changes, invented numeric glucose values, and medical thresholds. Medical questions are referred to qualified care professionals.')
doc.add_heading('3.3 Stage B Multi Session Dialogue',2)
para('The dialogue request specifies CBT or person-centered therapy, a short, medium, or long length profile, and three to six sessions. Each session has a goal, ending state, and at least eight dialogue turns. Turns carry stable IDs, speaker, text, emotional state, and belief state. A family member or caregiver may speak when suitable. The prompt asks for client agency, misunderstandings or ruptures where appropriate, intervention consequences, and unresolved material, with therapy-specific differences between collaborative CBT formulation and person-centered empathic reflection.')
para('The dialogue must remain original and synthetic. It may create fictional context to make a case coherent, but source_refs identify the seed that motivated the case; they do not show that every dialogue statement is supported by a book passage. Generated glucose statements must not become clinical evidence. A narrow automated guard rejects common numeric values explicitly paired with mg/dL or mmol/L in schema-v2 dialogue; this is not a full medical safety filter.')
doc.add_heading('3.4 Stage C Inference Annotations',2)
para('The model annotates one session per request. For each turn it records known facts, competing hypotheses where plausible, supporting evidence, contradictions, confidence, uncertainty, client beliefs, therapist decision and rationale, intervention consequence, emotional change, and safety flags. Each session also receives a progress summary, belief changes, unresolved issues, alliance observations, and safety notes. The validator requires the annotation turn IDs to cover that session exactly once and maps each annotation to the actual dialogue participant.')
doc.add_heading('3.5 Longitudinal inference and participant state',2)
para('inference_ledger.jsonl stores deterministic, append-only hypothesis records across sessions. It carries claims, subjects, evidence references, contradictions, confidence, uncertainty, and revision history. Model hypotheses start as unverified; generated text alone does not promote them to facts. participant_state_ledger.jsonl stores per-participant beliefs, emotion, behavioral intentions, knowledge changes, evidence, contradictions, and uncertainty. The next session request receives the prior participant snapshot so that persistence and change are represented over time.')
doc.add_heading('3.6 Source and medical provenance',2)
para('Therapy source_refs are inherited from the scenario seed and copied into downstream artifacts. Optional glucose_knowledge.json is a separate registry for medical context. Only entries marked verified and complete with knowledge ID, claim, title, URL, source date, reviewer, applicable population, and limitations are sent to generation. A curator must verify every claim against its cited source before setting that status. therapy_source_refs and medical_source_refs are distinct so book-derived therapy concepts are not confused with medical claims.')
doc.add_heading('3.7 Checkpoints, routing, and recovery',2)
para('The pipeline writes append-only JSONL checkpoints for blueprints, conversations, individual annotation sessions, merged annotations, inference revisions, and participant-state revisions. Resume indexes use the latest valid row and retain earlier rows. Invalid annotations are not considered complete. When older conversations lack stable identities, resume appends canonical session, turn, and participant IDs; complete ordered annotation checkpoints using local numeric or t1…tN aliases can be mapped to those IDs without another model call. Partial, duplicated, or reordered checkpoints are retried. Failed provider responses are preserved under corpus_failures/.')
para('CORPUS_BLUEPRINT_PROVIDER/MODEL, CORPUS_DIALOGUE_PROVIDER/MODEL, and CORPUS_ANNOTATION_PROVIDER/MODEL can route stages to different models or providers; blank settings inherit LLM_PROVIDER and its configured model. The run manifest and artifact rows record the actual stage routes. Per-provider/model pacing supports configured RPM/TPM limits, retries use backoff, and cooldown markers persist quota blocks. Records run sequentially by default; CORPUS_MAX_CONCURRENCY enables bounded threads across records while sessions within one record remain ordered. --batch-size groups progress and caps the records queued per group; it does not reduce the number of API calls.')
code('python main.py generate --count 1000 --batch-size 5')
para('In resume mode, --count is the desired record ID range, not an additional quantity. Each record normally needs one blueprint request, one dialogue request, and one annotation request per session. The run is checkpointed so interruption does not require restarting completed stages.')

doc.add_heading('4. Output files and record relationships',1)
table(['Artifact','Contents','Relationship'],[
('book_chunks.jsonl','Page-aware source text chunks with chunk_id, book, language, method and page bounds.','Primary extracted text unit.'),
('strategies_raw.json','Unmerged strategy candidates.','Each item should carry source_refs.'),
('scenario_seeds.json','Book-grounded seed summaries and presenting situations.','Primary input to blueprint generation.'),
('strategies.json','Deduplicated strategy catalogue.','Built from raw strategies.'),
('scenarios.json','Earlier synthetic scenario variants.','Built from seeds; not conversations.'),
('scenario_blueprints.jsonl','Fictional client blueprint records.','record_id and source_refs connect to seeds.'),
('glucose_scenario_taxonomy.json','Optional additive list of topic labels; built-in taxonomy includes 13 glucose themes.','Controls deterministic scenario-topic rotation.'),
('glucose_knowledge.json','Optional curator-reviewed medical facts with provenance and limitations.','Only complete verified records enter prompts.'),
('conversations.jsonl','Glucose-centred multi-session fictional dialogues.','Same record_id as blueprint; includes topic metadata and participant identities.'),
('annotation_parts.jsonl','Per-session hypotheses, evidence references, summaries, and participant updates.','Session-level checkpoints used to resume safely.'),
('conversation_annotations.jsonl','Merged turn annotations and session summaries.','One logical complete annotation row per record ID.'),
('inference_ledger.jsonl','Append-only hypothesis revisions, evidence, uncertainty, and status.','Hypotheses remain unverified unless independently reviewed.'),
('participant_state_ledger.jsonl','Per-participant belief, emotion, intention, and knowledge snapshots.','Revisions preserve state across sessions.'),
('generation_metrics.jsonl','Request latency, pacing wait, outcome, route, and estimated token counts.','Operational estimates; not provider billing totals.'),
('corpus_run_manifest.json','Run configuration, target, language plan, and actual stage routes.','Describes resume target and model routing.'),
('corpus_quality_report.json','Language, modality, glucose-topic, source, session, duplicate, and annotation coverage counts.','Descriptive QA; not a clinical quality score.'),
('corpus_failures/','Raw response and error diagnostics.','Used to inspect malformed or content-invalid responses.'),
('migration_report.json','Summary of a copied legacy corpus migration.','Written in the destination; originals remain unchanged.')],[1.8,2.7,2.3])
para('The canonical synthetic dialogue file is output/conversations.jsonl (or the configured output directory). It should contain complete conversation objects; a row with empty session objects is not a usable conversation. Annotation data is separate. Do not treat scenarios.json as a counselling transcript.')

doc.add_heading('5. Source grounding and bilingual coverage',1)
para('Traceability is inherited through scenario seeds. The generator copies seed source_refs into blueprint, conversation, and annotation records. This identifies which extracted seed motivated a fictional record; it does not prove that every generated sentence is entailed by a cited page. The generated client and dialogue must remain marked synthetic. Optional medical source references are kept separate from therapy-book references.')
para('Seed planning round-robins over the source-file and modality buckets present in scenario_seeds.json. It improves distribution across available buckets but cannot create missing books, language editions, modalities, or page coverage. The language plan alternates English and Simplified Chinese by default; it does not create aligned translation pairs. The two records are generated independently from the planned seed order.')
para('OCR and language detection can fail on short, mixed-language, or corrupted text. Review Chinese source excerpts and seed text for Unicode integrity before a large generation run. If corrupted text enters a seed, the prompts and resulting data can inherit it.')

doc.add_heading('6. Validation and quality controls',1)
para('The standard validate command checks the earlier strategy, scenario, and rubric outputs. validate-corpus checks blueprint and conversation linkage, valid multi-session dialogue structure, stable turn and participant identities, per-session checkpoint coverage, one-to-one turn annotation coverage, participant consistency, glucose metadata structure, and inference/state ledger references and statuses. audit-corpus writes corpus_quality_report.json with descriptive language, modality, glucose-topic, source-reference, session-count, exact-duplicate, and annotation-coverage measures. Neither command assesses medical truth, therapeutic quality, bilingual fluency, or clinical suitability.')
code('python main.py validate-corpus')
code('python main.py audit-corpus')
bullets([
'Review examples from each language, modality, seed source, glucose topic, and length profile before using the data.',
'Confirm sessions have meaningful client and therapist turns, stable identities, and plausible changes in emotion and beliefs.',
'Confirm annotations distinguish known facts from hypotheses and retain evidence, uncertainty, contradictions, and therapist decision consequences.',
'Check therapy source_refs against book_chunks.jsonl and cited pages. Verify medical claims separately against a qualified source curator.',
'Review bilingual fluency, Unicode integrity, repetition, glucose safety, and whether generated details remain clearly fictional.',
'Keep held-out evaluation material separate from training examples. Qualified review is required before research or model training use.'
])

doc.add_heading('7. Configuration and commands',1)
table(['Setting','Purpose / operational note'],[
('LLM_PROVIDER','Provider selector used by generation and extraction. Confirm the active .env value; duplicate keys can be confusing because dotenv behavior uses the first occurrence by default.'),
('Provider credentials and model','Configure the API key/model for the selected hosted provider, or OLLAMA_URL and OLLAMA_MODEL for Ollama.'),
('CORPUS_BLUEPRINT_*','Optional provider/model override for blueprint generation.'),
('CORPUS_DIALOGUE_*','Optional provider/model override for dialogue generation.'),
('CORPUS_ANNOTATION_*','Optional provider/model override for inference annotations.'),
('OUTPUT_DIR','All pipeline outputs and corpus checkpoints are rooted here.'),
('CORPUS_RUN_MODE','resume continues output root; new creates an isolated run directory.'),
('CORPUS_RUN_ID','Optional name for an isolated run.'),
('CORPUS_MAX_CONCURRENCY','Maximum independent records in flight; default 1. Process-local locking means do not run multiple generators against the same output folder.'),
('CORPUS_RETRIES','Request retries for transient, malformed, or semantically incomplete model output.'),
('PROVIDER_RPM_LIMIT / PROVIDER_TPM_LIMIT','Per-provider pacing settings such as NVIDIA_RPM_LIMIT and NVIDIA_TPM_LIMIT; unset means the scheduler cannot use those limits.'),
('MAX_OUTPUT_TOKENS / REQUEST_TIMEOUT','Generation ceiling and request timeout. Large multi-session JSON can hit token ceilings.'),
('glucose_scenario_taxonomy.json','Optional additive JSON array of glucose topic labels.'),
('glucose_knowledge.json','Optional registry; only provenance-complete verified medical records are included in prompts.'),
('OCR_MODE / OCR_LANGUAGES','Controls scanned PDF OCR and its language packs.'),
('CHUNK_CHARS / CHUNK_OVERLAP','Chunk size and overlap for book extraction.')],[2.0,4.8])
doc.add_heading('Typical initial run',2)
code('python main.py ingest')
code('python main.py extract')
code('python main.py build --variants-per-seed 3')
code('python main.py validate')
code('python main.py generate --count 10 --batch-size 2')
code('python main.py validate-corpus')
code('python main.py audit-corpus')
para('After inspecting a pilot corpus, increase --count in resume mode. Confirm that .env points to the intended provider before starting, especially after switching between Gemini and Ollama.')
para('To copy a legacy corpus into a separate destination, run migrate-corpus --destination <empty-directory>. The copy receives stable IDs where they are missing; migration does not edit the source folder or repair unsafe clinical content.')

doc.add_heading('8. Known implementation limits and recommended next steps',1)
table(['Limit','Why it matters','Next improvement'],[
('Seed-limited and seed-anchored coverage','Balancing can only rotate through source/modality buckets that exist; a seed reference motivates but does not entail generated dialogue.','Expand and review seed coverage; consider passage-linked evidence briefs for stronger grounding.'),
('Model response variability','Responses can be malformed, truncated, or structurally plausible but semantically incomplete.','Retain nested schemas, content validators, request metrics, retries, and failed-response artifacts.'),
('Clinical and bilingual quality','Structural checks cannot measure modality fidelity, natural Chinese, realism, or medical correctness.','Use qualified bilingual and clinical reviewers plus task-specific evaluations before training use.'),
('Medical evidence curation','Only verified knowledge records enter prompts, but verification depends on an external qualified curator.','Maintain source, date, reviewer, population, and limitations for each verified claim.'),
('Provider-native batch APIs','The current implementation uses standard request calls; concurrency is record-level threads, not provider batch submission.','Add provider-specific batch adapters if asynchronous bulk jobs become necessary.'),
('Concurrency scope','Rate scheduling and checkpoint locks are shared within one process; sessions in a record stay sequential.','Use one generator per output directory and tune concurrency against actual provider limits.'),
('Bilingual alignment','Language alternation produces separate language records, not paired translations.','If aligned evaluation pairs are needed, generate from a shared language-neutral blueprint and review equivalence.'),
('Narrow glucose value guard','The automated guard catches common numeric values paired with mg/dL or mmol/L, not every unsafe or misleading statement.','Keep numeric readings out of generation and require human medical-safety review for any proposed clinical use.')],[1.65,2.45,2.7])

doc.add_heading('9. Mental model',1)
para('Treat the project as two linked systems. The book path builds a reviewable therapy knowledge layer from source pages. The corpus path uses those therapy seeds to create fictional glucose-related client cases and dialogues, then tracks what each participant says, what is inferred, what remains uncertain, and how beliefs and emotions change. Therapy-source traceability, synthetic-case labels, medical knowledge provenance, and participant identities serve different roles and should remain distinct in downstream datasets.')
para('For large-scale work, inspect the seed distribution and glucose topics, generate a small bilingual pilot, validate structure, audit coverage, and review examples with qualified people before increasing the target. Monitor stage routes, request metrics, failures, and resumable checkpoint counts. The quality report is a coverage tool, not evidence of clinical effectiveness or safety.')

# Footer and metadata
for section in doc.sections:
    f=section.footer.paragraphs[0]; f.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    rr=f.add_run('Therapy Book Pipeline | Architecture Guide | Page '); rr.font.size=Pt(8); rr.font.color.rgb=RGBColor(100,110,120)
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); f._p.append(field)
doc.core_properties.title='Therapy Book Pipeline Architecture and Operating Guide'
doc.core_properties.subject='Detailed architecture and pipeline documentation'
doc.core_properties.author='therapy_book_pipeline project'
doc.save(OUT)
print(OUT)
