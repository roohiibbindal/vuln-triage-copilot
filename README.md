# Vulnerability Triage Copilot

Predicts the **CVSS v3.1 vector** of a newly published CVE from its description alone. It also
finds the most likely **CWE weaknesses**, and a **local LLM** writes a triage report grounded in
those weaknesses. Trained and evaluated on 177k real NVD records with a strictly temporal split.

![Dashboard](screenshots/01_main_dashboard.png)

---

## Problem

Every new CVE needs a severity (CVSS) and a weakness class (CWE) before a security team can
prioritise it. NIST's National Vulnerability Database used to add both, but its analysis backlog
has grown since 2024. The data in this project shows the shift:

| Publication window | Vectors scored by NIST analysts | Vectors scored only by the vendor/CNA |
|---|---|---|
| 2022–2023 (train) | 93% | 7% |
| Jul 2024 – Jun 2025 (test) | 47% | 53% |
| Jul 2025 – Jun 2026 (monitor) | 33% | 67% |

When a CVE comes with no score, or only the vendor's own, analysts have to read the advisory and
score it by hand. This project produces a first-pass vector in under half a second, plus a
CWE-grounded report. Every prediction comes with its confidence, the alternatives, and similar
past CVEs, so an analyst can accept, correct or escalate it.

## What it does

* **CVSS vector prediction**: 8 classifiers, one per base metric (AV, AC, PR, UI, S, C, I, A).
  The base score comes from the official CVSS v3.1 formula, not a regressor. That formula
  reproduces NVD's published score for **171,290 / 171,290** vectors.
* **Score uncertainty**: per-metric probabilities pushed through the formula over all 2,592
  vectors give an expected score and P(LOW/MEDIUM/HIGH/CRITICAL).
* **CWE identification**: rank fusion of hybrid BM25 + dense retrieval over the MITRE CWE
  catalog, a similarity-weighted vote from the nearest historical CVEs, and a supervised CWE
  classifier.
* **Grounded LLM report**: Qwen2.5-0.5B-Instruct runs on CPU (Ollama is optional). Output is
  validated with Pydantic, citations are checked against the retrieved context, and a template
  fallback takes over if validation fails.
* **MLOps**: MLflow tracking (SQLite), drift and performance monitoring per quarter, request logging,
  Docker, GitHub Actions CI, and 43 tests.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline"]
        NVD[(NVD API)] --> PRE[Validate + label<br/>temporal split]
        CWE[(MITRE CWE)] --> IDX
        KEV[(CISA KEV)] --> PRE
        PRE --> CL[TF-IDF + LogReg / LightGBM]
        PRE --> TR[MiniLM multi-task<br/>frozen / fine-tuned]
        CL & TR --> ENS[Ensemble weight<br/>fitted on val]
        PRE --> IDX[CWE chunks + history<br/>FAISS / BM25]
        PRE --> CC[CWE classifier]
        IDX & CC --> FT[RRF weights<br/>tuned on val]
        CL & TR & ENS & FT --> ML[(MLflow)]
    end
    subgraph Online["Serving"]
        UI[Streamlit] -->|REST| API[FastAPI]
        API --> P1[CVSS ensemble<br/>+ constrained decoding<br/>+ CVSS formula]
        API --> P2[CWE fusion:<br/>catalog + kNN + classifier]
        P1 & P2 --> P3[Qwen2.5 report<br/>Pydantic + grounding checks]
        API --> LOG[(request log)] --> MON[Monitoring]
    end
    ENS & FT & IDX & CC -. artifacts .-> API
```

**Request path (`POST /triage`).** Pydantic validates the input. The ensemble predicts eight
probability vectors, and decoding takes the argmax per metric. It does not allow an all-None
C/I/A triple, because a 0.0 score never occurs in published data. The base score and the
severity distribution are then computed. Next, CWE candidates are fused from three rankers, and
the KEV status and a rule-based priority are attached. The LLM gets the description, the
predicted vector and the top-4 CWEs with their mitigation text. Its JSON is validated, and the
grounding checks run. The request is then logged. More detail, and why each design choice was
made: [docs/architecture.md](docs/architecture.md).

## Technology stack

| Area | Used | Why |
|---|---|---|
| Data | `requests`, pandas, pyarrow | NVD API 2.0 (paged, cached per 120-day window), CWE XML, KEV JSON |
| Classical ML | scikit-learn (TF-IDF, LogisticRegression, chi² selection, SGD), LightGBM | Strong, fast and explainable baselines for short technical text |
| Deep learning | PyTorch, Hugging Face Transformers | Multi-task MiniLM fine-tuned on CPU |
| Retrieval | sentence-transformers, FAISS, rank-bm25 | Hybrid lexical + semantic search, plus historical kNN |
| LLM | Qwen2.5-0.5B-Instruct (transformers) or any Ollama model | Free and local, runs on 8 GB RAM |
| Serving | FastAPI, Pydantic, Uvicorn, Streamlit, Plotly | Typed API, plus a UI that only talks to the API |
| MLOps | MLflow (SQLite backend), pytest, Docker Compose, GitHub Actions | Tracking, tests, reproducible deploy |

## Data

Sources are the NVD CVE API (CVEs published **2022-01-01 to 2026-06-30**), the MITRE CWE catalog
v5.0, and CISA KEV. Validation drops rejected or disputed records (7,362) and descriptions under
40 characters (85), leaving 177,735 clean CVEs, of which 171,290 have a CVSS v3.1 vector.

| Split | Published | Labelled rows |
|---|---|---|
| train | 2022 – 2023 | 53,751 |
| val | Jan – Jun 2024 | 19,905 |
| test | Jul 2024 – Jun 2025 | 41,743 |
| monitor | Jul 2025 – Jun 2026 | 55,891 |

The split is by publication date because the service scores *future* CVEs. A random split would
leak near-identical advisories from the same vendor bulletin. Class imbalance is strong: AV is
0.85% Physical, AC is 3.8% High and A is 1.8% Low. The full dataset card, with label sources and
known issues, is in [docs/data.md](docs/data.md).

## Methodology

### What is trained, fine-tuned or used pretrained

| Component | How it was built | Data |
|---|---|---|
| TF-IDF + Logistic Regression (×8) | Trained from scratch. C × class_weight chosen by 3-fold stratified CV per metric | train |
| TF-IDF + chi² top-4,000 + LightGBM (×8) | Trained from scratch, with fixed hyperparameters | train |
| MiniLM frozen + MLP heads | Pretrained encoder (all-MiniLM-L6-v2), only the heads trained | train (16k sample) |
| MiniLM multi-task fine-tuned | Fine-tuned: embeddings and layers 0–1 frozen, layers 2–5 and 8 heads trained | train (all 53.7k) |
| Ensemble | Weighted average of LogReg and fine-tuned MiniLM, with the weight chosen on val | val |
| CWE classifier (TF-IDF + SGD, 166 classes) | Trained from scratch | train + val |
| Rank-fusion weights | Grid search on val. A temporary classifier fitted on train only is used here, so the weights never see their own answers | val |
| Embedding model, LLM | Pretrained, used as is | – |

### Classical ML
Features are word 1–2-grams plus character 3–5-grams (120k features: 60k of each). Character n-grams
keep the signal in identifiers like `ioctl`, `mod_rewrite` and `.php`. Logistic regression is tuned
per metric. The CV picked `class_weight="balanced"` for 5 of the 8 metrics, the imbalanced ones,
and C = 4 for 7 of the 8. C = 4 is the top of the grid, so widening the grid is listed under
future work. The LightGBM variant adds chi² feature selection, so trees grow on the 4,000 most
label-associated n-grams. Interpretability comes from LogReg coefficients, globally
(`classical_top_terms.json`, e.g. *PR=N ← "unauthenticated"*, *S=C ← "xss"*) and per request
(coefficient × TF-IDF, shown in the UI).

### Deep learning
One encoder feeds eight linear heads, with mean pooling and dropout. The loss is the mean of eight
cross-entropies with inverse-sqrt-frequency class weights. Fine-tuning settings: AdamW with lr 8e-5,
linear warm-up (6%), gradient clipping at 1.0, max length 160 (5.6% of descriptions are truncated)
and batch size 32. To make CPU training practical:
* Embeddings and the two lowest layers are frozen.
* Batches are **length-bucketed**: shuffled, then sorted by length within pools of 1,600, so most
  padding disappears.

Together these brought the cost to about 0.75 s per step on 2 cores, validation included, and 2 epochs
over 53.7k rows took 42 minutes. The checkpoint is selected on validation macro-F1. In an earlier 16k-row run,
the class-weighted validation loss and macro-F1 pointed to different epochs, so the selection
criterion was aligned with the rest of the project.

### Retrieval (RAG)
* **Ingestion and chunking.** CWE entries (956 weaknesses) are flattened into overview text: name,
  description, extended description, alternate terms and consequences. The text is split into
  160-word windows with a 40-word overlap, giving 1,022 chunks. Each chunk keeps the CWE id and
  name. `Observed_Examples` are excluded because they quote real CVEs and would leak answers.
* **Retrieval.** BM25 and dense (MiniLM + FAISS inner product) results are combined by weighted
  min-max fusion. The cross-encoder reranker (ms-marco-MiniLM) was evaluated and switched off
  because it lowered recall (see the results).
* **Historical kNN.** 67,442 earlier CVEs are embedded, and the neighbours with cosine ≥ 0.3 vote
  for their CWEs, weighted by similarity.
* **Fusion.** Weighted reciprocal-rank fusion of catalog, kNN and classifier rankings. The weights
  (0.5 / 0.5 / 1.0) were tuned on validation for recall@4, because the top 4 CWEs are exactly the
  LLM's context.

### LLM report generation
The LLM never sets the score, the CWE candidates or the priority. Those come from models and
rules. It writes the summary, the affected component (information extraction), the attack
scenario, the choice of one CWE *from the candidates*, and 2–4 actions that cite a CWE. The prompt
contains a filled-in JSON skeleton, which raised first-pass validity a lot on a 0.5B model.
`coerce()` repairs only *types*, such as a one-element list turned into a string, and never fills
in missing content. One retry passes back the validation error. After that the deterministic
template is used. Each response carries grounding checks: is the selected CWE in the context, do
the cited sources come from the context, how much of each action's wording is supported by the
cited mitigation, and does the named component appear in the description.

## Results

All numbers are produced by the scripts and stored in `evaluation/results/*.json`. Test = **41,743
CVEs published Jul 2024 – Jun 2025**, after the training data. Model choices (ensemble weight,
checkpoints, fusion weights, retriever settings) used validation data only.

### CVSS prediction (test)

| Model | Metric accuracy | Metric macro-F1 | Exact vector | Score MAE | Score within ±1 | Severity accuracy | High/Critical recall |
|---|---|---|---|---|---|---|---|
| Majority class | 0.614 | 0.295 | 0.105 | 2.93 | 0.207 | 0.131 | 1.000 |
| TF-IDF + LogReg | 0.844 | 0.743 | 0.358 | 1.04 | 0.637 | 0.629 | 0.817 |
| TF-IDF + chi² + LightGBM | 0.843 | 0.744 | 0.356 | 1.02 | 0.641 | 0.638 | 0.777 |
| MiniLM frozen + MLP | 0.790 | 0.663 | 0.214 | 1.28 | 0.560 | 0.556 | 0.770 |
| MiniLM fine-tuned | 0.855 | 0.756 | 0.395 | 0.99 | 0.649 | 0.645 | 0.789 |
| **Ensemble (0.5 LogReg + 0.5 MiniLM)** | **0.861** | **0.761** | **0.409** | **0.96** | **0.666** | **0.647** | 0.808 |

Per-metric accuracy of the ensemble: AV 0.930, AC 0.922, PR 0.784, UI 0.926, S 0.934, C 0.809,
I 0.811, A 0.768.

![Per-metric F1](evaluation/figures/per_metric_f1.png)

**What the experiments showed**

* **Fine-tuning matters.** A frozen encoder with an MLP head lost to TF-IDF (0.663 vs 0.743
  macro-F1). Fine-tuning the top four layers beat it (0.756). Training data mattered too: the same
  recipe on 16k rows reached 0.730. That earlier run used plain argmax decoding and a
  checkpoint chosen by validation loss (`transformer_finetune_16k_results.json`).
* **The models are complementary.** Averaging the lexical and contextual models helped every
  headline metric. The weight 0.5 was chosen on validation from a grid of 0.2–0.8.
* **Constrained decoding** came out of error analysis. The worst errors were predictions of
  C:N/I:N/A:N, which give a score of 0.0, made because each impact head was only mildly unsure.
  Choosing the most probable non-zero impact triple brought the share of 0.0 predictions from
  2.2% to 0% for LightGBM and cut its score MAE from 1.12 to 1.02 (ablation in
  `model_comparison.json`).
* **Label source is the largest error factor.** The ensemble reaches 0.905 metric accuracy on
  NVD-scored test CVEs and 0.821 on vendor-scored ones. Severity accuracy is 0.727 vs 0.576.
  The model learned NVD's scoring habits, and vendors score differently.
* Severity accuracy (0.647) is much lower than per-metric accuracy, because one wrong metric near
  a band boundary changes the band. Two thirds of predicted scores are within ±1.0 of the
  published score.

![Severity confusion](evaluation/figures/severity_confusion.png) ![Training curves](evaluation/figures/transformer_training_curves.png)

### CWE retrieval (400 test CVEs, 108 distinct CWEs)

| Method | R@1 | R@5 | R@10 | MRR@10 | Latency |
|---|---|---|---|---|---|
| BM25 | 0.388 | 0.540 | 0.600 | 0.450 | 5 ms |
| Dense (MiniLM + FAISS) | 0.203 | 0.458 | 0.560 | 0.308 | 17 ms |
| Hybrid (weighted) | 0.425 | 0.598 | 0.673 | 0.502 | 21 ms |
| Hybrid + cross-encoder rerank | 0.375 | 0.563 | 0.625 | 0.456 | 584 ms |
| Historical-CVE kNN vote | 0.568 | 0.788 | 0.840 | 0.666 | 31 ms |
| Supervised CWE classifier | **0.755** | **0.870** | 0.900 | **0.808** | 25 ms |
| Hybrid + kNN + classifier (RRF, equal weights) | 0.663 | 0.853 | 0.900 | 0.752 | 61 ms |
| **Served: same, val-tuned weights** | 0.688 | 0.853 | **0.913** | 0.767 | 61 ms |

![Retrieval](evaluation/figures/retrieval_comparison.png)

* Searching the catalog alone is weak. CWE text is abstract ("improper neutralization…") and CVE
  text is concrete. Past CVEs connect the two vocabularies, which is why the kNN vote beats every
  catalog method.
* The generic ms-marco cross-encoder **hurt** (R@5 fell from 0.598 to 0.563) and cost about 0.6 s
  per request, so it is off.
* On validation, the tuned fusion beat the classifier alone at recall@4 (0.790 vs 0.773). On test,
  the classifier alone is better at R@1 to R@5. Fusion only wins at R@10. The served weights are
  still the ones chosen on validation, and the disagreement is reported rather than re-tuned on
  test. Fusion is still needed for the 4% of test CVEs whose CWE is outside the classifier's 166
  classes, and catalog retrieval supplies the mitigation text.

### LLM reports (25 test CVEs, Qwen2.5-0.5B-Instruct, CPU)

| Measure | Value |
|---|---|
| Valid JSON on the first attempt / after one repair | 96% / 100% (template fallback 0%) |
| Selected CWE inside the retrieved context | 100% (no hallucinated CWE ids) |
| Action citations pointing to retrieved CWEs | 100% |
| Mean lexical support of actions by cited mitigation text | 0.43 |
| Affected component found in the description | 100% |
| Answer relevance (cosine of summary vs description) | 0.86 |
| LLM's CWE choice matches NVD (exact / parent-child) | 80% / 84% |
| True CWE present in the 4-item context | 88% |
| Latency (mean / p90) | 28.1 s / 32.9 s, at 8.7 tokens/s, 1,026 prompt and 244 completion tokens on average |
| Cost | $0 (local) |

These grounding checks are automatic, lexical and structural. They do not prove that every
sentence is factually right. On these 25 CVEs the LLM's CWE choice was as accurate as simply
taking the top retrieval candidate (80% each). The LLM adds the prose, not better
classification.

### Drift and monitoring (TF-IDF + LogReg, per quarter after training)

![Drift](evaluation/figures/drift_over_time.png)

Per-metric accuracy falls from 0.879 (2024 Q1) to 0.806 (2026 Q2). Exact-vector match falls from
0.46 to 0.27. Two causes show up in the data:
1. **Label source**: the share of vendor-scored labels rises from 27% to 71%.
2. **New input population**: the Linux kernel CNA began publishing in 2024. Its CVEs are 0.06% of
   training data but 4–15% of every later quarter, with long commit-message-style text. From
   2024 Q2 the OOV rate is 15–27%, against 5.9% in training.

Description-length PSI is above the 0.2 alert threshold in 8 of the 10 quarters from 2024 Q1 on. Predicted-severity PSI stays
below 0.05, which means the outputs look stable even while accuracy drops. That gap is why the
monitor also tracks labelled performance and the input mix, not only the predictions.

### Serving performance (measured locally, 2 vCPU, no GPU)

| Path | Latency |
|---|---|
| `/triage` without report (ensemble + retrieval), 21 requests | p50 412 ms, max 479 ms |
| `/triage` with LLM report, 5 requests | 26–43 s |
| Fine-tuned MiniLM batch inference | 7.0 ms per CVE |

## Application screenshots

All screenshots were captured from the running app with `scripts/capture_screenshots.py`
(Playwright), against real model outputs.

**1. Dashboard.** `app/streamlit_app.py` → `GET /experiments`. Headline test metrics for every
model, CWE retrieval comparison, and severity mix per split.
![Dashboard](screenshots/01_main_dashboard.png)

**2. Triage a CVE.** `POST /triage`. Load a held-out CVE (here CVE-2024-38475, Apache mod_rewrite,
in KEV) or paste text. The view shows the predicted vector, base and expected score, priority, and
the published NVD vector for comparison. The prediction is CRITICAL 9.8 against a published 9.1,
both critical. The only metric that differs is Availability.
![Triage](screenshots/02_core_functionality.png)

**3. ML predictions.** `TriageService.predict_cvss`. Each metric shows the predicted value, its
probability and the runner-up (A:H 58% vs A:N 40% is the single wrong metric), the severity
distribution from the CVSS formula, and the LogReg terms behind the prediction.
![ML predictions](screenshots/03_ml_predictions.png)

**4. Deep learning.** `POST /predict` once per model. The same CVE is scored by all five models
against the published vector, alongside training curves for both MiniLM variants. The fine-tuned
model gets AV wrong on this CVE and the ensemble gets it right.
![Deep learning](screenshots/04_deep_learning.png)

**5. GenAI report.** `vulntriage/llm/report.py`. The Qwen2.5-0.5B report with token count, latency
and attempts, plus the grounding checks: the selected CWE comes from the context, and every action
cites a retrieved CWE.
![GenAI report](screenshots/05_genai_workflow.png)

**6. RAG retrieval.** `vulntriage/rag/retriever.py`. Fused CWE candidates with MITRE mitigation
text, a check against the published CWE (CWE-116, rank 1), and the nearest historical CVEs
with their vectors.
![RAG](screenshots/06_rag_agentic_workflow.png)

**7. Experiments.** `GET /experiments`. Per-metric F1 for each model, accuracy by label source
(NVD vs CNA), the severity confusion matrix, and the LogReg tuning table.
![Experiments](screenshots/07_analytics_dashboard.png)

**8. Monitoring.** `GET /monitoring`. Quarterly performance on real labels, input-mix drift (CNA
share, Linux-kernel share, OOV rate), PSI table, and live API traffic statistics.
![Monitoring](screenshots/08_model_monitoring.png)

## Setup and run on Windows (Command Prompt)

Requirements: Windows 10/11, Python 3.10–3.13 (3.12 recommended), Git, and about 6 GB of free disk.
A GPU is not needed. All commands are for **CMD** and are run from the project folder.

```bat
:: 1. Extract the ZIP (or use Explorer: right-click > Extract All)
tar -xf vuln-triage-copilot.zip
cd vuln-triage-copilot

:: 2. Open in VS Code
code .

:: 3-5. Virtual environment + dependencies (CPU PyTorch first)
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

:: 6. Configuration (all values optional; a free NVD API key makes the download ~8x faster)
copy .env.example .env
notepad .env
```

```bat
:: 7. Download data (~185k CVEs, ~15 min without an API key; resumable)
python scripts\download_data.py

:: 8. Validate, label, split
python scripts\preprocess.py

:: 9. Classical models (~25 min on 2 cores)
python scripts\train_classical.py

:: 10. Deep learning (frozen ~20 min; fine-tune ~50 min on 2 cores)
python scripts\train_transformer.py --variant frozen
python scripts\train_transformer.py --variant finetune

:: Ensemble weight, CWE classifier, retrieval index, fusion weights
python scripts\compare_models.py
python scripts\train_cwe_classifier.py
python scripts\build_index.py
python scripts\tune_fusion.py

:: 11. Evaluation and reports
python scripts\evaluate_retrieval.py
python scripts\monitor_drift.py
python scripts\evaluate_llm.py --n 25
python scripts\make_figures.py
```

`scripts\windows\run_pipeline.bat` runs steps 7–11 in order and stops at the first failing step.
On a laptop with 8 GB of RAM, close other heavy apps during fine-tuning. Setting
`transformer.max_train_rows: 16000` in `configs\config.yaml` cuts fine-tuning to about 15 minutes
(the earlier experiment shows it costs about 0.026 macro-F1).

```bat
:: 12. Start the backend (window 1) - docs at http://127.0.0.1:8000/docs
.venv\Scripts\activate.bat
uvicorn api.main:app --host 127.0.0.1 --port 8000

:: 13. Start the frontend (window 2) - opens http://localhost:8501
.venv\Scripts\activate.bat
streamlit run app\streamlit_app.py

:: 14. Tests (fast unit tests, then integration tests that use the trained models)
python -m pytest -m "not slow" -q
python -m pytest -m slow -q

:: 16. Stop services: press Ctrl+C in each window, then
deactivate
```

The first start of the API downloads Qwen2.5-0.5B (about 1 GB) into the Hugging Face cache. To
run without an LLM, put `VT_LLM_BACKEND=none` in `.env`. To use Ollama instead, install it, run
`ollama pull qwen2.5:1.5b`, and set `VT_LLM_BACKEND=ollama`.

### 15. Docker

Train on the host first (steps 7–10 and the index step). The containers mount `data\`, `models\`
and `evaluation\`.

```bat
docker compose up --build
:: UI: http://localhost:8501   API: http://localhost:8000/docs
docker compose down
```

Run the whole pipeline inside the container instead:
`docker compose --profile pipeline run --rm pipeline`.

### 17. Upload to GitHub

```bat
git init
git add .
git commit -m "Vulnerability Triage Copilot: CVSS prediction, CWE retrieval, grounded LLM reports"
git branch -M main
git remote add origin https://github.com/<your-username>/vuln-triage-copilot.git
git push -u origin main
```

`.gitignore` keeps `data\`, `models\`, `mlruns\`, `logs\` and `.env` out of the repository.

## API

Interactive docs are served at `/docs`. Every body is validated by Pydantic (`api/schemas.py`).

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Loaded models, LLM backend, index sizes |
| POST | `/predict` | `{description, model?}` → vector, score, severity, per-metric probabilities, expected score, explanation terms |
| POST | `/retrieve` | `{description, top_k}` → CWE candidates with mitigations + similar CVEs |
| POST | `/triage` | `{description, cve_id?, model?, generate_report}` → everything above, plus priority, KEV flag, LLM report, grounding checks and timings |
| POST | `/cvss/score` | `{vector}` → official base score and severity |
| GET | `/cve/{id}` | Held-out CVE with its published vector (for comparisons) |
| GET | `/cve-samples` | Sample held-out CVEs for the UI |
| GET | `/experiments` | All result JSON files |
| GET | `/monitoring` | Drift report + live request statistics |

```bat
curl -X POST http://127.0.0.1:8000/triage -H "Content-Type: application/json" -d "{\"description\": \"SQL injection in the login page of Acme HelpDesk 4.2 allows remote unauthenticated attackers to execute arbitrary SQL commands via the username parameter.\", \"generate_report\": false}"
```

Errors: invalid input returns 422, an unknown model returns 400, and missing trained artifacts
return 503.

## Testing

`pytest` runs 43 tests. Of these, 39 are unit and API tests that need no trained models (run in CI),
and 4 are integration tests against the trained artifacts. The tests cover:
* the CVSS formula against reference vectors, and constrained decoding;
* NVD record flattening and validation rules;
* CWE XML parsing, including the leakage exclusion;
* chunking, RRF, hybrid and kNN retrieval (using a deterministic hashing encoder);
* PSI;
* LLM output parsing, repair, retry, fallback and hallucination flags (using a fake backend);
* API validation and error codes;
* an end-to-end triage on real models.

## Limitations

* **Severity accuracy is 65%.** This is a first-pass triage aid. An analyst should confirm the
  vector before it is used for SLAs, especially when `min_confidence` is low (the UI shows it).
* **Thin descriptions cannot be scored reliably.** Text like "data races can occur in unlock"
  carries almost no CVSS evidence, and these make up most of the largest errors
  (`classical_worst_errors.csv`).
* **Labels mix NVD and vendor scoring practice.** Vendor-scored CVEs are predicted noticeably
  worse.
* **The score distribution treats the eight metrics as independent.** They are not: C, I and A are
  correlated.
* **LLM quality is limited by a 0.5B model on CPU.** About 28 s per report. The grounding checks
  are lexical and structural, not a full fact check. The evaluation set has 25 CVEs.
* **Fusion weights tuned on validation did not transfer cleanly to test** (see the retrieval
  results). The LogReg C grid ends at its best value.
* No exploit-likelihood model. KEV is used as a flag, not predicted.
* The NVD data changes daily, so re-downloading gives slightly different counts.

## Future improvements

* Fine-tune a security-domain encoder (SecureBERT, CySecBERT), or all layers on a GPU, and model
  the C/I/A dependency jointly (a structured output head).
* Train with label-source awareness, either by weighting NVD labels or adding a source token, and
  check calibration (temperature scaling) so confidence can drive routing.
* Add exploit-likelihood prediction (EPSS-style) using KEV as a positive label.
* Retrain on a schedule when the label-performance monitor alerts, and add a quarterly
  champion/challenger evaluation.
* Use a larger local LLM (Qwen2.5-3B, quantised via Ollama), with NLI-based faithfulness scoring.

## Repository layout

```
api/                 FastAPI app and request schemas
app/                 Streamlit front end
configs/config.yaml  all tunable settings
src/vulntriage/
  data/              NVD / CWE / KEV download, validation, splitting
  models/            classical (TF-IDF) and transformer CVSS models
  rag/               hybrid retriever, CWE classifier
  llm/               LLM backends, report schema, grounding checks
  inference/         TriageService (end-to-end pipeline)
  monitoring/        PSI / drift utilities
  cvss.py            CVSS v3.1 formula, constrained decoding, score distribution
  evaluation.py      shared metrics
scripts/             pipeline steps (+ scripts/windows/*.bat)
evaluation/          results JSON/CSV and figures produced by the scripts
screenshots/         captured from the running app
tests/               unit, API and integration tests
docs/                architecture and dataset card
```

## License and data notice

The code is MIT licensed. This product uses the NVD API but is not endorsed or certified by the
NVD. CWE content is © MITRE, used under the CWE terms of use. The KEV catalog is from CISA (public
domain).
