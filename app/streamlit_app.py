"""Streamlit front end. Every number shown is fetched from the FastAPI backend.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.getenv("VT_API_URL", "http://127.0.0.1:8000").rstrip("/")
SEV_COLORS = {"NONE": "#9aa5b1", "LOW": "#3f9c5a", "MEDIUM": "#d4a017", "HIGH": "#e0672b", "CRITICAL": "#b3261e"}
MODEL_LABELS = {
    "ensemble": "Ensemble (LogReg + MiniLM)", "transformer_finetune": "MiniLM fine-tuned",
    "transformer_frozen": "MiniLM frozen + MLP", "logreg": "TF-IDF + LogReg", "lightgbm": "TF-IDF + chi2 + LightGBM",
}

st.set_page_config(page_title="Vulnerability Triage Copilot", page_icon="🛡️", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 1rem;}
    .sev {display:inline-block;padding:4px 12px;border-radius:6px;color:white;font-weight:600;font-size:0.95rem}
    .vec {font-family: ui-monospace, Consolas, monospace; font-size: 0.95rem; background:#f1f3f5; padding:4px 8px; border-radius:4px}
    div[data-testid="stMetricValue"] {font-size: 1.6rem;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30, show_spinner=False)
def api_get(path: str):
    r = requests.get(f"{API}{path}", timeout=60)
    r.raise_for_status()
    return r.json()


def api_post(path: str, payload: dict, timeout: int = 300):
    r = requests.post(f"{API}{path}", json=payload, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"{r.status_code}: {r.json().get('detail', r.text)}")
    return r.json()


def sev_badge(sev: str) -> str:
    return f'<span class="sev" style="background:{SEV_COLORS.get(sev, "#666")}">{sev}</span>'


try:
    health = api_get("/health")
except Exception as exc:  # backend down: say so plainly instead of rendering empty widgets
    st.error(f"Backend not reachable at {API}. Start it with `uvicorn api.main:app`. ({exc})")
    st.stop()

with st.sidebar:
    st.markdown("### 🛡️ Vulnerability Triage Copilot")
    page = st.radio("Page", ["Dashboard", "Triage a CVE", "Model comparison", "Experiments", "Monitoring"],
                    label_visibility="collapsed")
    st.divider()
    st.caption(f"API: `{API}`")
    st.caption(f"LLM: `{health['llm_backend'] or 'none'}` · `{health['llm_model'] or 'template fallback'}`")
    st.caption(f"CWE entries indexed: {health['cwe_entries']:,}")
    st.caption(f"Historical CVEs indexed: {health['history_cves']:,}")


def model_picker(key: str) -> str:
    models = health["cvss_models"]
    default = models.index(health["default_model"]) if health["default_model"] in models else 0
    return st.selectbox("CVSS model", models, index=default, format_func=lambda m: MODEL_LABELS.get(m, m), key=key)


# ------------------------------------------------------------------------------------------------
def page_dashboard():
    st.title("Vulnerability Triage Copilot")
    st.write("Predicts CVSS v3.1 base metrics from a CVE description, retrieves matching CWE weaknesses "
             "and writes a grounded triage report with a local LLM.")
    exp = api_get("/experiments")
    data = exp.get("data_report", {})
    ens = exp.get("model_comparison", {})
    ret = exp.get("retrieval_results", {}).get("results", {})

    c = st.columns(4)
    rows = data.get("rows_per_split", {})
    c[0].metric("CVEs processed", f"{sum(rows.values()):,}")
    c[1].metric("Labelled for training", f"{data.get('labelled_rows_per_split', {}).get('train', 0):,}")
    best = ens.get("best_model")
    if best:
        h = ens["test"][best]
        c[2].metric("Per-metric accuracy (test, ensemble)" if best == "ensemble" else "Per-metric accuracy (test)",
                    f"{h['mean_metric_accuracy']:.1%}")
        c[3].metric("Base-score MAE (test)", f"{h['base_score_mae']:.2f}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Held-out test results (CVEs published Jul 2024 to Jun 2025)")
        if ens.get("test"):
            df = pd.DataFrame(ens["test"]).T[["mean_metric_accuracy", "mean_metric_macro_f1", "exact_vector_match",
                                                "base_score_mae", "severity_accuracy"]]
            df.columns = ["metric acc.", "metric macro-F1", "exact vector", "score MAE", "severity acc."]
            df.index = [MODEL_LABELS.get(i, i) for i in df.index]
            st.dataframe(df.style.format("{:.3f}").highlight_max(axis=0, subset=[c for c in df.columns if c != "score MAE"],
                                                                   color="#d3f0dc")
                         .highlight_min(axis=0, subset=["score MAE"], color="#d3f0dc"), width="stretch")
            st.caption("Green = best per column. Model selection used the validation split only.")
        st.caption("Temporal split: train 2022-2023, validation H1 2024, test H2 2024 to H1 2025.")
    with right:
        st.subheader("CWE retrieval (test CVEs)")
        if ret:
            rdf = pd.DataFrame(ret).T[["recall@1", "recall@5", "mrr@10"]].dropna()
            fig = px.bar(rdf.reset_index().melt(id_vars="index"), x="value", y="index", color="variable",
                         barmode="group", orientation="h", height=330, labels={"index": "", "value": ""})
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
            st.plotly_chart(fig, width="stretch")
    st.subheader("Label distribution shift: share of each severity by split")
    sev = pd.DataFrame(data.get("severity_distribution_per_split", {})).T
    if not sev.empty:
        sev = sev.reindex(["train", "val", "test", "monitor"]).dropna(how="all")
        fig = px.bar(sev.reset_index().melt(id_vars="index"), x="index", y="value", color="variable",
                     color_discrete_map=SEV_COLORS, height=260, labels={"index": "split", "value": "share"})
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------------------------------------
def page_triage():
    st.title("Triage a CVE")
    samples = api_get("/cve-samples?n=12")
    opts = ["(type your own)"] + [f"{s['cve_id']}  [{s['severity']}{', KEV' if s['in_kev'] else ''}]  {s['snippet']}..." for s in samples]
    pick = st.selectbox("Load a held-out test CVE (never seen in training)", opts)
    truth = None
    default_text = ("A heap-based buffer overflow in the TIFF image parser of ExampleViewer before 4.2.1 allows a remote "
                    "attacker to execute arbitrary code via a crafted file that a user opens.")
    cve_id = None
    if pick != opts[0]:
        cve_id = pick.split()[0]
        truth = api_get(f"/cve/{cve_id}")
        default_text = truth["description"]
    text = st.text_area("CVE description", default_text, height=120)
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        model = model_picker("triage_model")
    with c2:
        gen = st.toggle("Generate LLM report", value=True)
    with c3:
        st.write("")
        go_btn = st.button("Run triage", type="primary", width="stretch")
    if go_btn:
        with st.spinner("Predicting, retrieving and generating..."):
            try:
                st.session_state["triage"] = api_post("/triage", {"description": text, "cve_id": cve_id, "model": model,
                                                                  "generate_report": gen})
                st.session_state["truth"] = truth
            except Exception as exc:
                st.error(str(exc))
    res = st.session_state.get("triage")
    if res:
        render_triage(res, st.session_state.get("truth"))


def render_triage(res: dict, truth: dict | None):
    p = res["prediction"]
    t = res["triage"]
    st.divider()
    c = st.columns([1.2, 1, 1, 1, 1.2])
    c[0].markdown(f"**Predicted severity**<br>{sev_badge(p['severity'])}", unsafe_allow_html=True)
    c[1].metric("Base score", p["base_score"])
    c[2].metric("Expected score", p["expected_score"])
    c[3].metric("Priority", t["priority"])
    c[4].metric("Latency (pred + retrieval)", f"{res['timings_ms']['cvss'] + res['timings_ms']['retrieval']:.0f} ms")
    st.markdown(f"Predicted vector: <span class='vec'>{p['vector']}</span> · model `{p['model']}` · {t['reason']}",
                unsafe_allow_html=True)
    if truth and truth.get("nvd_vector"):
        same = truth["nvd_vector"] == p["vector"]
        st.markdown(f"Published vector ({truth['label_source'].upper()}): <span class='vec'>{truth['nvd_vector']}</span> "
                    f"→ {truth['base_score']} {sev_badge(truth['severity'])} {'✅ exact match' if same else ''}",
                    unsafe_allow_html=True)
    if res["in_kev"]:
        st.warning("This CVE is in the CISA Known Exploited Vulnerabilities catalog.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Per-metric prediction")
        rows = []
        for k, m in p["metrics"].items():
            runner_up = sorted(m["probabilities"].items(), key=lambda kv: -kv[1])[1]
            rows.append({"metric": f"{k} · {m['name']}", "confidence": m["confidence"],
                         "label": f"{m['value_name']}  {m['confidence']:.0%}   (next: {runner_up[0]} {runner_up[1]:.0%})"})
        df = pd.DataFrame(rows)
        fig = px.bar(df, x="confidence", y="metric", orientation="h", text="label", height=330, range_x=[0, 1],
                     color="confidence", color_continuous_scale=["#f4a259", "#5b8e7d"], range_color=[0.4, 1],
                     labels={"metric": "", "confidence": "probability of the predicted value"})
        fig.update_traces(textposition="inside", insidetextanchor="start", textfont_color="white")
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False,
                          yaxis={"categoryorder": "array", "categoryarray": df["metric"].tolist()[::-1]})
        st.plotly_chart(fig, width="stretch")
        if p.get("constrained_adjustment"):
            st.caption(f"Constrained decoding changed {', '.join(p['constrained_adjustment'])} to avoid an all-None impact vector.")
    with right:
        st.subheader("Severity probability")
        sp = p["severity_probabilities"]
        fig = go.Figure(go.Bar(x=list(sp.keys()), y=list(sp.values()), marker_color=[SEV_COLORS[k] for k in sp]))
        fig.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Metric probabilities propagated through the CVSS formula over all 2,592 vectors (independence assumed).")
        if p.get("explanation_top_terms"):
            st.markdown("**Terms pushing the LogReg prediction**")
            for k, terms in p["explanation_top_terms"].items():
                if terms:
                    st.markdown(f"`{k}={p['metrics'][k]['value']}` ← " + ", ".join(f"*{x['term']}*" for x in terms[:5]))

    st.subheader("Retrieved CWE weaknesses")
    if truth and truth.get("cwe_ids"):
        ids = [c["cwe_id"] for c in res["retrieval"]["candidates"]]
        ranks = {c: (ids.index(c) + 1 if c in ids else None) for c in truth["cwe_ids"]}
        found = [f"{c} (rank {r})" for c, r in ranks.items() if r]
        st.markdown("Published CWE: " + ", ".join(f"`{c}`" for c in truth["cwe_ids"]) + " → " +
                    (("✅ retrieved: " + ", ".join(found)) if found else "❌ not in the top 5 for this CVE"))
    for i, cnd in enumerate(res["retrieval"]["candidates"]):
        with st.expander(f"{i + 1}. {cnd['cwe_id']}: {cnd['name']}  (fused score {cnd['score']:.4f})", expanded=i == 0):
            st.write(cnd["description"])
            for m in cnd["mitigations"][:2]:
                st.markdown(f"- **{m['phase'] or 'Mitigation'}:** {m['text'][:400]}")
            st.markdown(f"[MITRE definition]({cnd['url']})")
    sims = res["retrieval"]["similar_cves"]
    if sims:
        st.subheader("Most similar historical CVEs")
        st.dataframe(pd.DataFrame(sims)[["cve_id", "similarity", "cvss31_vector", "cwe_ids", "description"]],
                     width="stretch", hide_index=True)

    llm = res.get("llm")
    if llm:
        st.subheader("Triage report")
        rep, g, u = llm["report"], llm["grounding"], llm["usage"]
        src = "LLM" if llm["generated_by"] == "llm" else "template fallback"
        st.caption(f"Generated by **{src}** · backend `{u['backend']}` · model `{u['model']}` · {u['completion_tokens']} "
                   f"output tokens · {u['seconds']} s · attempts {u['attempts']}")
        a, b = st.columns([3, 2])
        with a:
            st.markdown(f"**Summary.** {rep['summary']}")
            st.markdown(f"**Affected component.** {rep['affected_component']}")
            st.markdown(f"**Attack scenario.** {rep['attack_scenario']}")
            st.markdown(f"**Weakness.** {rep['selected_cwe']}: {rep['cwe_rationale']}")
            st.markdown("**Recommended actions**")
            for act in rep["recommended_actions"]:
                st.markdown(f"- {act['action']} *(source: {act['source']})*")
        with b:
            st.markdown("**Grounding checks**")
            checks = {
                "Selected CWE is among retrieved candidates": g["selected_cwe_in_context"],
                "Action sources are retrieved CWEs": f"{g['action_sources_in_context']:.0%}",
                "Mean lexical support of actions": f"{g['mean_action_support']:.0%}",
                "Component appears in description": g["component_grounded_in_description"],
            }
            for k, v in checks.items():
                icon = "✅" if v is True else ("❌" if v is False else "•")
                st.markdown(f"{icon} {k}: **{v}**" if not isinstance(v, bool) else f"{icon} {k}")
            if llm["errors"]:
                st.warning("; ".join(llm["errors"]))


# ------------------------------------------------------------------------------------------------
def page_compare():
    st.title("Model comparison on one CVE")
    st.write("The same description scored by every trained CVSS model: two classical baselines, the frozen and the "
             "fine-tuned MiniLM, and the ensemble.")
    samples = api_get("/cve-samples?n=12")
    pick = st.selectbox("Held-out test CVE", [s["cve_id"] for s in samples], index=1)
    truth = api_get(f"/cve/{pick}")
    st.text_area("Description", truth["description"], height=100, disabled=True)
    rows = []
    for m in health["cvss_models"]:
        p = api_post("/predict", {"description": truth["description"], "model": m})
        row = {"model": MODEL_LABELS.get(m, m), "vector": p["vector"].replace("CVSS:3.1/", ""), "score": p["base_score"],
               "severity": p["severity"], "min conf.": p["min_confidence"]}
        row["metrics correct"] = sum(p["metrics"][k]["value"] == v for k, v in
                                     (x.split(":") for x in truth["nvd_vector"].split("/")[1:]))
        rows.append(row)
    st.markdown(f"Published vector: <span class='vec'>{truth['nvd_vector']}</span> → **{truth['base_score']}** "
                f"{sev_badge(truth['severity'])} ({truth['label_source'].upper()})", unsafe_allow_html=True)
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)
    exp = api_get("/experiments")
    hist = {k[len("transformer_"):-len("_results")]: v["history"] for k, v in exp.items()
            if k in ("transformer_frozen_results", "transformer_finetune_results")}
    if hist:
        st.subheader("Transformer training curves")
        frames = []
        for variant, h in hist.items():
            d = pd.DataFrame(h)
            frames.append(d.melt(id_vars="epoch", value_vars=["train_loss", "val_loss"]).assign(variant=variant))
        d = pd.concat(frames)
        fig = px.line(d, x="epoch", y="value", color="variable", facet_col="variant", markers=True, height=300,
                      facet_col_spacing=0.08)
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_xaxes(matches=None, dtick=1)
        fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), legend_title_text="")
        st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------------------------------------
def page_experiments():
    st.title("Experiments")
    exp = api_get("/experiments")
    comp = exp.get("model_comparison", {})
    if comp:
        st.subheader("Per-metric macro-F1 on the test split")
        rows = []
        for model, per in comp.get("test_per_metric_f1", {}).items():
            for metric, f1 in per.items():
                rows.append({"model": MODEL_LABELS.get(model, model), "metric": metric, "macro_f1": f1})
        fig = px.bar(pd.DataFrame(rows), x="metric", y="macro_f1", color="model", barmode="group", height=330)
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
        a, b = st.columns(2)
        with a:
            st.subheader("Accuracy by label source (test)")
            src = pd.DataFrame({MODEL_LABELS.get(m, m): {k: v["mean_metric_accuracy"] for k, v in s.items()}
                                for m, s in comp.get("test_by_label_source", {}).items()}).T
            st.dataframe(src.style.format("{:.3f}"), width="stretch")
            st.caption("nvd = scored by NIST analysts; cna = scored by the vendor/CNA. Training labels mix both.")
        with b:
            st.subheader("Severity confusion (best model, test)")
            sc = comp.get("best_severity_confusion")
            if sc:
                fig = px.imshow(sc["matrix"], x=sc["labels"], y=sc["labels"], color_continuous_scale="Blues",
                                labels=dict(x="predicted", y="actual"), height=320)
                fig.update_traces(texttemplate="%{z:,}")
                fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
                st.plotly_chart(fig, width="stretch")
    cls = exp.get("classical_results", {}).get("tuning", {})
    if cls:
        st.subheader("Logistic regression tuning (3-fold CV, macro-F1)")
        st.dataframe(pd.DataFrame({k: {"C": v["best_params"]["C"], "class_weight": str(v["best_params"]["class_weight"]),
                                       "cv_macro_f1": round(v["cv_macro_f1"], 4)} for k, v in cls.items()}).T, width="stretch")
    ret = exp.get("retrieval_results")
    if ret:
        st.subheader(f"CWE retrieval on {ret['n_queries']} test CVEs")
        rdf = pd.DataFrame(ret["results"]).T
        cols = [c for c in ["recall@1", "recall@3", "recall@5", "recall@10", "lenient_recall@5", "context_precision@5",
                            "mrr@10", "mean_latency_ms"] if c in rdf]
        st.dataframe(rdf[cols].astype(float).style.format("{:.3f}"), width="stretch")
    llm = exp.get("llm_eval")
    if llm:
        st.subheader(f"LLM report evaluation ({llm['n']} test CVEs, {llm['model']})")
        st.dataframe(pd.DataFrame([llm["summary"]]).T.rename(columns={0: "value"}), width="stretch")


# ------------------------------------------------------------------------------------------------
def page_monitoring():
    st.title("Monitoring")
    mon = api_get("/monitoring")
    drift = mon.get("drift")
    if drift:
        w = pd.DataFrame(drift["windows"])
        has_perf = w["performance"].notna()
        perf = pd.json_normalize(w.loc[has_perf, "performance"].tolist())
        perf.index = w.loc[has_perf, "window"].tolist()
        st.subheader("Performance per quarter after training (TF-IDF + LogReg, real NVD labels)")
        c = st.columns(3)
        last = w.iloc[-1]
        c[0].metric("Latest window", last["window"], f"status: {last['status']}", delta_color="off")
        c[1].metric("OOV rate (latest vs train)", f"{last['oov_rate']:.1%}", f"{last['oov_rate'] - drift['reference']['oov_rate']:+.1%}",
                    delta_color="inverse")
        c[2].metric("Labelled share (latest)", f"{last['labelled_share']:.0%}")
        fig = px.line(perf.reset_index().melt(id_vars="index", value_vars=["mean_metric_accuracy", "severity_accuracy",
                                                                           "exact_vector_match"]),
                      x="index", y="value", color="variable", markers=True, height=280, labels={"index": "quarter"})
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
        st.subheader("What changed in the input stream")
        src = w[["window", "cna_label_share", "linux_kernel_share", "oov_rate"]].melt(id_vars="window")
        fig = px.line(src, x="window", y="value", color="variable", markers=True, height=240)
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="", yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Training reference: Linux-kernel share {drift['reference'].get('linux_kernel_share', 0):.1%}, "
                   f"OOV rate {drift['reference']['oov_rate']:.1%}. The kernel CNA started publishing in 2024, and "
                   "vendor (CNA) scores replaced NVD scores as NVD's analysis backlog grew.")
        st.subheader("Drift indicators (PSI vs training data)")
        cols = ["window", "n", "psi_description_length", "psi_predicted_severity", "max_label_psi", "oov_rate",
                "mean_confidence", "cna_label_share", "linux_kernel_share", "status"]
        st.dataframe(w[[c for c in cols if c in w]], width="stretch", hide_index=True)
        st.caption(f"PSI alert threshold {drift['psi_alert_threshold']}; 'watch' from half of it.")
    live = mon.get("live")
    st.subheader("Live API traffic")
    if live:
        c = st.columns(4)
        c[0].metric("Requests logged", live["n_requests"])
        c[1].metric("p50 latency", f"{live['latency_ms_p50']:.0f} ms")
        c[2].metric("p95 latency", f"{live['latency_ms_p95']:.0f} ms")
        c[3].metric("Low-confidence share", f"{live['low_confidence_share']:.0%}")
        st.dataframe(pd.DataFrame(live["recent"]), width="stretch", hide_index=True)
    else:
        st.info("No /triage requests logged yet.")


{"Dashboard": page_dashboard, "Triage a CVE": page_triage, "Model comparison": page_compare,
 "Experiments": page_experiments, "Monitoring": page_monitoring}[page]()
