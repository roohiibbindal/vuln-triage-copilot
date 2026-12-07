# Architecture and design decisions

## Data flow

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (scripts/)"]
        NVD[(NVD CVE API 2.0)] --> DL[download_data.py]
        CWEX[(MITRE CWE XML)] --> DL
        KEV[(CISA KEV JSON)] --> DL
        DL --> PRE[preprocess.py<br/>validation, CVSS labels,<br/>temporal split]
        PRE --> TC[train_classical.py<br/>TF-IDF + LogReg / LightGBM]
        PRE --> TT[train_transformer.py<br/>MiniLM frozen / fine-tuned]
        TC --> CMP[compare_models.py<br/>ensemble weight on val]
        TT --> CMP
        PRE --> IDX[build_index.py<br/>CWE chunks + history embeddings]
        IDX --> RE[evaluate_retrieval.py]
        CMP --> MON[monitor_drift.py]
        PRE --> CC[train_cwe_classifier.py]
        IDX & CC --> TF[tune_fusion.py<br/>RRF weights on val]
        TC & TT & IDX --> LE[evaluate_llm.py]
        TC & TT & CMP & RE & LE & MON --> MLF[(MLflow, SQLite)]
    end
    subgraph Online["Online service"]
        UI[Streamlit app] -->|HTTP JSON| API[FastAPI]
        API --> SVC[TriageService]
        SVC --> CV[CVSS models<br/>+ constrained decoding<br/>+ CVSS 3.1 formula]
        SVC --> RET[CWE ranking<br/>BM25 + FAISS hybrid<br/>+ historical-CVE kNN<br/>+ CWE classifier, weighted RRF]
        SVC --> LLM[Local LLM<br/>Qwen2.5 via transformers / Ollama]
        LLM --> VAL[Pydantic schema +<br/>grounding checks]
        SVC --> LOG[(requests.jsonl)]
    end
    TC & TT & CMP & IDX & CC & TF -.artifacts in models/.-> SVC
    MON -.drift_report.json.-> API
```

## Request lifecycle (`POST /triage`)

1. **Validation** – Pydantic checks the description length and the CVE id format.
2. **CVSS prediction** – the selected model returns a probability vector for each of the
   eight base metrics. Decoding takes the argmax per metric, except that an all-None
   C/I/A triple (score 0.0) is replaced by the most probable triple with some impact.
   The base score comes from the official CVSS v3.1 formula (`vulntriage/cvss.py`), which
   reproduces NVD's published score for all 171,290 labelled CVEs in the dataset.
3. **Severity distribution** – metric probabilities are pushed through the formula over all
   2,592 possible vectors to give an expected score and P(severity band). This treats the
   metrics as independent.
4. **Retrieval** – BM25 and dense (MiniLM + FAISS) rankings over 1,022 CWE chunks are fused
   by weighted min-max scores. This catalog ranking is then fused (weighted RRF, weights tuned on
   validation) with a similarity-weighted CWE vote from the nearest historical CVEs and with a
   supervised CWE classifier. A cross-encoder reranker is available (`rag.use_rerank`) but off,
   because it lowered recall in evaluation.
5. **Priority** – a transparent rule (KEV listing, then severity). The LLM does not set it.
6. **Report** – the LLM gets the description, the predicted vector and the top-4 CWEs with
   mitigation text. Its JSON is validated against `LLMReport`, retried once with the
   validation error, and otherwise replaced by a deterministic template. Citations are checked
   against the context and the outcome is returned with the report.
7. **Logging** – a compact record goes to `logs/requests.jsonl` for the monitoring page.

## Why these choices

| Decision | Alternative considered | Reason |
|---|---|---|
| Predict 8 metrics, compute score with the formula | Regress the score directly | Every output is a valid, explainable vector; analysts work with vectors, not bare numbers |
| Temporal split (train 2022-23, test Jul 2024 – Jun 2025) | Random split | The service scores *new* CVEs; random splits leak advisories from the same vendor bulletin |
| Partial fine-tuning (embeddings + 2 lowest layers frozen), length-bucketed batches | Full fine-tuning, fixed-length padding | CPU budget: about 0.75 s per step on 2 cores, so 2 epochs over 53.7k rows take 42 min. Freezing was not ablated against full fine-tuning (it was not affordable on CPU) |
| Hybrid retrieval + historical kNN vote | Dense only | CWE descriptions are abstract ("improper neutralization..."), CVE text is concrete; past CVEs bridge that vocabulary gap |
| Observed_Examples excluded from the CWE index | Index full entries | They quote real CVE ids and text, which would leak test answers |
| LLM writes prose only; vector, CWE candidates and priority come from models/rules | Let the LLM score severity | Small local models are unreliable at numeric judgement; separating duties keeps outputs auditable |
| Qwen2.5-0.5B-Instruct (transformers) default, Ollama optional | Hosted API | No paid service or key; runs on an 8 GB laptop |
| SQLite MLflow backend | File store | MLflow 3 puts the file store in maintenance mode |
