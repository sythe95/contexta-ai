# Contexta AI benchmark

The synthetic pilot has two document families, four revisions, and ten manually labeled questions. It exercises the evaluation workflow with original text. The portfolio baseline will use a larger corpus of published revisions.

The [public seed](public/manifest.json) adds 11 labeled questions over the Django 5.1 and 5.2 release notes and the Flask 3.0.0 and 3.1.0 configuration guides. Django supplies development questions and Flask supplies held-out questions. The manifest pins source revisions and file hashes. Upstream license notices accompany the source documents. The synthetic pilot covers table questions while the public set grows.

The [expanded set](public/expanded.json) has 34 questions over eight documents. Development covers Django and Click. Held-out evaluation covers Flask and pytest. The Click and pytest documents are verbatim excerpts of tagged changelogs. Their source and excerpt coverage are listed in the manifest. Both manifests remain runnable so the initial six-question development measurement can be replayed independently.

The [second expansion](public/expanded-v2.json) has 50 questions over ten documents. It adds 16 held-out questions based on the pandas 2.1.0 and 2.2.0 installation guides, including eight table lookups and five cross-version table comparisons. Use the 34-question manifest to replay the existing development reference. The second expansion changes the indexed corpus, so a future run on that manifest needs its own reference.

The [100-question reference corpus](public/reference-v1.json) expands to 14 documents across seven families. Django, Click, and PostgreSQL supply 32 development questions. Flask, pytest, pandas, and Git supply 68 held-out questions. The PostgreSQL documents are text extracted from the tagged SGML release notes. Git’s documents preserve the tagged release notes verbatim. The manifest records the representation, source, and content hash for each added document.

## Run from the repository root

Use the Python environment from the Windows quickstart and the local model settings and provider credentials in `.env`. Supply a fixed model ID to replay a baseline.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.run --validate
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/manifest.json --validate
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/expanded.json --validate
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/expanded-v2.json --validate
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/reference-v1.json --validate
.\.venv\Scripts\python.exe -m benchmarks.run --split dev --model "<provider/model-id>" --output benchmarks/runs/pilot-dev
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/expanded.json --split dev --model "<provider/model-id>" --output benchmarks/runs/expanded-dev
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/reference-v1.json --split dev --model "<provider/model-id>" --output benchmarks/runs/reference-v1-dev
```

The output directory must be new. Every run ingests only the manifest documents into its own index. Both splits query the same corpus, including distractor documents. The split controls which questions are asked. Use `--allow-auto` for a pilot if the provider's automatic model selection is acceptable.

For an interrupted run with saved responses, rerun the original command with the same output directory, manifest, model, settings, and `--resume`. Shut down the original worker first. The runner checks the saved question order and configuration, reuses the persisted index, and appends the remaining results. Run metadata records each restart position. The first-query measurement remains from the original session.

The first query runs after ingestion, with a fresh workflow instance and the embeddings already warm. It is reported separately and repeated in the warm suite. This measurement includes workflow initialization and is a first-query latency, while a true process cold start would also include dependency imports and model loading during ingestion. Warm latency measures the production query workflow in process. API transport, upload-side summaries, and SQLite query tracking are outside that measurement.

## Outputs

- `run.json` records the manifest and document hashes, Git commit and tracked dirty state, environment versions, and effective non-secret settings.
- `questions.jsonl` records each response, prompt version, retry count, evidence matches, ordered generation context, available workflow-stage rankings, and provider telemetry.
- `summary.json` reports outcome counts and metrics overall, by category, and by document family.
- `review.json` is a worksheet for reviewers. Check each factual claim against its cited passage and count unsupported or uncited claims as failures. If a response explicitly withholds the requested answer for lack of evidence, mark it as abstained. Use zero claims for a pure abstention. A provider failure is recorded separately and excluded from the human-review worksheet.

After completing the worksheet, run:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.run --score-review --output benchmarks/runs/pilot-dev
```

A precise section, quotation, or valid chunk reference can identify a supporting passage. A filename alone is insufficient under the passage-level rubric, even if the answer is correct. For a comparison claim, check that its citations cover each version it refers to. Count repeated wording of the same claim once.

Use `answer_correct` to record whether the response gives the full expected answer without material contradictions. For an unanswerable question, a justified abstention is correct. Apply this judgment independently from citation quality. The review summary reports how many questions received a correctness judgment so partial reviews remain visible.

Evidence recall at K averages the fraction of labeled quotations found in the first K final context passages, with exact file matches and normalized whitespace. A comparison passes retrieval only when every required quotation is present. A quote split across chunks is counted as a miss. Page metadata matches are logged separately. The original baseline used a PDF loader that flattened pages and defaulted the page to 1. Versioned ingestion preserves extracted PDF page locations. Metrics use successful queries and report failures separately. p95 uses the nearest-rank definition. Missing provider costs stay null. Claim support and abstention use human review, since lexical overlap cannot verify factual claims.

Keep the 100-question manifest fixed for comparisons against its development baseline. Assign entire document families to development or held-out splits when creating a new manifest. Manually verify PDF quote locations against the rendered pages if PDFs are added. Record quality and latency limits for each measured development corpus, along with the Git revision used for replay.

## Frozen NVIDIA replay

Follow the Windows quickstart through local model setup. Run the benchmark from the repository root in a separate PowerShell session with an NVIDIA API credential set as `OPENROUTER_API_KEY` in `.env`. These commands select the frozen model, endpoint, generation budget, and recorded retrieval settings. [Windows quickstart](../README.md#windows-quickstart)

```powershell
$env:LLM_BASE_URL = "https://integrate.api.nvidia.com/v1"
$env:SSL_VERIFY = "true"
$env:MAX_TOKENS = "2048"
$env:EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
$env:RERANKER_MODEL_PATH = "cross-encoder/ms-marco-MiniLM-L6-v2"
$env:CHUNK_SIZE = "4000"
$env:CHUNK_OVERLAP = "600"
$env:TOP_K = "25"
$env:MAX_RETRIES = "1"
$env:MIN_CONFIDENCE = "0.45"
$benchmarkModel = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/reference-v1.json --validate
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/reference-v1.json --split dev --cutoff 5 --scope-comparisons --model $benchmarkModel --output benchmarks/runs/frozen-dev
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/reference-v1.json --split heldout --cutoff 5 --scope-comparisons --model $benchmarkModel --output benchmarks/runs/frozen-heldout
```

Both runs build a fresh index over the same 14 pinned documents. The held-out split asks questions from four document families excluded from development questions. The comparison tests supply the reference revision pair explicitly, so their scores measure evidence retrieval, verification, and answer correctness after revision selection. End-to-end correctness includes all attempted questions. Review answers and citations using each run's `review.json` and the rubric above, then score both worksheets.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.run --score-review --output benchmarks/runs/frozen-dev
.\.venv\Scripts\python.exe -m benchmarks.run --score-review --output benchmarks/runs/frozen-heldout
```

For end-to-end accuracy, divide the number of correct answers by all attempted questions in `summary.json`. Warm latency includes the in-process query workflow and hosted model calls. A replay from this checkout uses the current application, which adds blank and truncated answer recovery and per-revision evidence checks after the frozen runs. The archived source hashes identify the code measured in those runs.

### Frozen evaluation results

Both runs used matching application, manifest, and runner hashes on Windows x64 with 12 logical CPUs and Python 3.10.11. One reviewer checked requested facts and comparison citations against the frozen labels. Exact reference quotation counts use the cited revision and page and normalize whitespace. Hosted generation can vary across runs. The archived results include run settings, dependency versions, source hashes, comparison breakdowns, and per-question review notes. [Development metadata](results/frozen-reference-v1/dev/run.json) · [Held-out metadata](results/frozen-reference-v1/heldout/run.json) · [Source hashes](results/frozen-reference-v1/source-snapshot.json)

| Metric | Development | Held-out |
|---|---:|---:|
| Correct answers | 32/32 (100%) | 53/68 (77.9%) |
| Correct comparisons | 9/9 | 10/16 |
| Reference comparison quotations cited | 18/18 | 21/32 |
| Factual claims supported by passage citations | 57/80 | 24/71 |
| Correct abstentions | 4/4 | 7/9 |
| Erroneous abstentions on answerable questions | 0/28 | 2/59 |
| Evidence recall at five | 100% | 89.8% |
| Median warm latency | 21.1 s | 27.7 s |
| p95 warm latency | 53.3 s | 58.4 s |

| Correct answers by question type | Development | Held-out |
|---|---:|---:|
| Lookup | 11/11 | 15/17 |
| Paraphrase | 8/8 | 10/13 |
| Table | — | 11/13 |
| Comparison | 9/9 | 10/16 |
| Unanswerable | 4/4 | 7/9 |

Held-out accuracy by family was 12/14 for Flask, 14/16 for Git, 20/26 for pandas, and 7/12 for pytest. [Development review](results/frozen-reference-v1/dev/review-summary.json) · [Held-out review](results/frozen-reference-v1/heldout/review-summary.json)

Five held-out responses were blank after their final model calls used all 2,048 output tokens for reasoning. The historical runner recorded them as successful executions in `summary.json`, and the answer review scored them as incorrect. Three comparisons marked complete lacked at least one requested fact. One was Flask’s permanent session lifetime, where neither cited excerpt included the 31-day default. Another example was pandas fastparquet, where both citations came from the compression table. One unanswerable Flask question received an unsupported zero for an unreported latency.

On the same 32 development questions, the earlier NVIDIA run scored 26/32 correct, including 4/9 comparisons. The frozen run scored 32/32 correct, including 9/9 comparisons. Warm p95 rose from 48.2 s to 53.3 s. Both runs used the same model and reference corpus. The latencies describe two hosted runs. [Earlier summary](results/frozen-reference-v1/nvidia-baseline-dev/summary.json) · [Earlier review](results/frozen-reference-v1/nvidia-baseline-dev/review-summary.json) · [Frozen summary](results/frozen-reference-v1/dev/summary.json)

## Provisional regression limits

### 100-question reference corpus

The development baseline attempted all 32 development questions. One interruption occurred after question 24. The resumed segment reused the original index and model settings. Thirty responses completed, and two returned a generation fallback after OpenRouter API status errors. All 28 answerable attempts contained every labeled passage in the first five contexts, including both versions for all nine comparisons. The human review marked the requested answers correct on all 30 completed responses and verified passage citations for 13 of 52 factual claims. Four unanswerable questions correctly abstained. Successful-query median latency was 18.5 seconds and p95 was 47.5 seconds, with mean reported model cost of $0.00111.

| Check | Provisional limit on the same 32 development questions |
|---|---|
| Verified answers | At least 30/32 end to end, counting generation failures as unsuccessful |
| Evidence recall at 5 | At least 95% among completed answerable questions. Inspect retrieval on failed attempts in the per-question log. |
| Both sides of comparisons | Required passages for all nine, including any attempts where generation fails |
| Abstention | 4/4 correct and zero erroneous abstentions |
| Claim citation support | At least 25% using the same passage-level rubric |
| Warm latency | Flag p95 above 59.4 seconds. Confirm on the same hardware and provider before calling it a regression. |

The baseline latency figures combine two sessions and exclude interrupted or failed generation attempts. Use a repeated, uninterrupted run to establish a tighter latency limit. The frozen evaluation above reports the 68 held-out questions separately.

### Historical 34-question corpus

The 18-question development reference uses `public/expanded.json`, cutoff 5, and `openai/gpt-oss-20b` through OpenRouter. For controlled comparisons, keep the manifest hash, cutoff, model, and hardware fixed. Change the pipeline feature under evaluation and record overrides. The reference produced 18 successful responses, 100% evidence recall, both sides of 5/5 comparisons, 3/3 correct abstentions, no erroneous abstentions, and 10/32 claims with verifiable passage citations.

| Check | Provisional limit |
|---|---|
| Completion | 18 successful responses |
| Evidence recall at 5 | At least 95% |
| Both sides of comparison | 5/5 |
| Abstention | 3/3 correct and zero erroneous abstentions |
| Claim citation support | At least the reference rate of 31.25% under the same review rubric |
| Warm latency | Flag p95 above 48.2 seconds, 25% above the measured 38.5 seconds. Repeat on the same machine and provider before treating the flag as a regression. |

These limits apply to the development sample. Report cost separately and revisit the latency limit after repeated runs. The p95 estimate is the slowest of 18 observations.

## Indexed retrieval benchmarks

```powershell
.\.venv\Scripts\python.exe -m benchmarks.search --output benchmarks/runs/hybrid-development
.\.venv\Scripts\python.exe -m benchmarks.search_scale --output benchmarks/runs/hybrid-scale
```

The first command uses the 32 frozen development questions and reports complete evidence at five passages for dense search, hybrid search, and hybrid search with cross-encoder reranking and neighbor expansion. That last measurement includes both reranking and expansion. It uses local models and skips hosted query planning and generation.

| Retrieval mode | All required evidence in top five | Both revisions in top five | Median retrieval stage |
|---|---:|---:|---:|
| Dense | 24/28 | 8/9 | 31.1 ms |
| Hybrid | 26/28 | 8/9 | 39.1 ms |
| Hybrid + reranking + expansion | 28/28 | 9/9 | 1.84 s |

The second command times warm keyword lookups at increasing corpus sizes. Its capped comparison fetches up to 10,000 Chroma passages and checks for a matching string. It omits the old Python ranker's overhead. The larger fixture places a known identifier at passage 12,001 and checks that it survives production fusion and reranking.

At 12,500 passages, median warm lookup was 197.7 ms for capped fetch and literal match and 5.0 ms for indexed BM25. The capped lookup missed the late identifier. Indexed retrieval placed it first after reranking. [Retrieval ablation](results/frozen-reference-v1/retrieval-ablation.json) · [Scale measurements](results/frozen-reference-v1/retrieval-scale.json)

## Revision comparison replay

```powershell
.\.venv\Scripts\python.exe -m benchmarks.compare --model "<provider/model-id>" --output benchmarks/runs/revision-comparisons
```

This replay uses a fixed provider model and supplies the two reference revision IDs for each development comparison. It measures evidence selection and verification independently of filename resolution. Gold-quote coverage requires the published label to appear in a returned quotation from the right revision and page. Review the per-question answers for equivalent excerpts and for the accuracy of any synthesized finding. Repeat `--question <id>` to replay specific development comparisons.

Run the full development sweep with the same revision scoping for comparison questions.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/reference-v1.json --split dev --scope-comparisons --model "<provider/model-id>" --output benchmarks/runs/full-development
```

The other development questions use the ordinary query route. The full replay records structured comparison results and traces in the per-question log.
