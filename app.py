"""LeadPulse AI - demo UI for the AI335L lead-qualification project.

Launch from the project root:   .venv/bin/streamlit run app.py

The app reads like the project report: Overview -> Score a Lead -> Compare Models -> Batch & ROI -> Advanced.
Everything shown is read from artifacts/ or computed live from the saved models;
model loading, preprocessing and scoring are delegated to src/predict.py and src/data.py.
"""
from __future__ import annotations

import html
import json
import time

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="LeadPulse AI | Lead Intent Scorer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from src import data, evaluate, models  # noqa: E402  (after set_page_config, which must be the first st call)
from src.predict import ARTIFACTS, LeadScorer, NURTURE_FRACTION, outreach_playbook, tier_of  # noqa: E402

SAMPLE_CSV = data.SAMPLE_DIR / "lead_scoring_sample.csv"
RESULTS_JSON = ARTIFACTS / "results.json"
CURVES_PNG = ARTIFACTS / "learning_curves.png"
NOT_PROVIDED = "(not provided)"
DISPLAY_NAMES = {"ann": "Dense ANN Baseline", "cnn": "1D-CNN", "bilstm": "Bi-LSTM"}

# Display-only routing bands (NOT validated on data); the rule itself lives in src.predict.tier_of
# (qualified = P >= the model's validation-tuned threshold; nurture = between NURTURE_FRACTION * it and it).
PREDS_CSV = ARTIFACTS / "eval_predictions.csv"
PROFILE_JSON = ARTIFACTS / "reference_profile.json"
NA_MSG = "N/A — run training/evaluation first (`python -m src.train` then `python -m src.evaluate`)."
TIERS = {
    "high": ("HIGH INTENT — PRIORITY OUTREACH", "#059669",
             "Route to a sales rep for priority outreach."),
    "nurture": ("NURTURE — DRIP SEQUENCE", "#D97706",
                "Enrol in an automated email drip sequence and re-score as engagement changes."),
    "low": ("LOW FIT — DEPRIORITIZE", "#DC2626",
            "Keep on a low-touch marketing list; avoid spending rep time."),
}
GREEN, AMBER, RED, ACCENT, MUTED, LINE = "#059669", "#D97706", "#DC2626", "#2563EB", "#64748B", "#E2E8F0"

# The Score tab shows only these fields up front; everything else sits in a "More fields" expander.
KEY_FIELDS = ["Lead Origin", "Lead Source", "Last Activity", "What is your current occupation",
              "TotalVisits", "Total Time Spent on Website"]
FEATURE_GROUPS = {
    "Engagement": ["TotalVisits", "Total Time Spent on Website", "Page Views Per Visit",
                   "Asymmetrique Activity Score", "Asymmetrique Profile Score"],
    "Funnel": ["Lead Origin", "Lead Source", "Last Activity", "Do Not Email",
               "A free copy of Mastering The Interview"],
    "Profile": ["What is your current occupation", "What matters most to you in choosing a course",
                "Specialization", "Country", "City",
                "Asymmetrique Activity Index", "Asymmetrique Profile Index"],
}
ASYM_SCORES = ["Asymmetrique Activity Score", "Asymmetrique Profile Score"]

CSS = """
<style>
:root{--bg:#F8FAFC;--card:#FFFFFF;--line:#E2E8F0;--txt:#0F172A;--mut:#64748B;--accent:#2563EB;}
.stApp{background:var(--bg);}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stHeader"]{display:none!important;visibility:hidden;}
.block-container{padding-top:2rem;padding-bottom:3rem;max-width:1300px;}
.lp-title{font-size:1.7rem;font-weight:800;color:var(--txt);line-height:1.2;} .lp-title span{color:var(--accent);}
.lp-sub{color:var(--mut);font-size:.95rem;margin-top:2px;}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin-bottom:12px;}
.lbl{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin-bottom:6px;font-weight:600;}
.big{font-size:3.4rem;font-weight:800;line-height:1.05;}
.mut{color:var(--mut);font-size:.88rem;}
.gauge{position:relative;height:14px;background:#EEF2F7;border:1px solid var(--line);border-radius:8px;margin:16px 0 34px;}
.gauge .fill{height:100%;border-radius:7px;} .gauge .tick{position:absolute;top:-5px;width:2px;height:22px;background:var(--txt);}
.gauge .tl{position:absolute;top:19px;transform:translateX(-50%);font-size:.68rem;color:var(--txt);white-space:nowrap;}
.badge{display:inline-block;font-weight:700;font-size:.92rem;padding:8px 14px;border-radius:8px;border:1px solid;}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;height:100%;min-height:172px;}
.kpi .v{font-size:1.8rem;font-weight:800;color:var(--accent);} .kpi .s{font-size:.78rem;color:var(--mut);}
.step{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;height:100%;min-height:150px;margin-bottom:16px;}
.step b{color:var(--accent);}
.serial{font-family:ui-monospace,Menlo,monospace;font-size:.8rem;line-height:1.65;background:#F1F5F9;border:1px solid var(--line);border-radius:8px;padding:12px 14px;word-break:break-word;}
.stTabs [data-baseweb="tab-list"]{gap:4px;}
.stTabs [data-baseweb="tab"]{padding:10px 18px;font-weight:600;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px;overflow:hidden;}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--line);border-radius:10px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def h(markup: str) -> None:
    """Render raw HTML (lines stripped so Markdown never treats it as a code block)."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


# --------------------------------------------------------------------------- loading
@st.cache_data
def load_results(_mtime: float) -> dict:
    return json.loads(RESULTS_JSON.read_text())


@st.cache_resource(show_spinner="Loading model artifact…")
def get_scorer(name: str, use_best_file: bool) -> LeadScorer:
    scorer = LeadScorer(None if use_best_file else name)
    scorer.score_one({c: None for c in scorer.feature_cols})  # warm-up so the first timed call is not graph tracing
    return scorer


@st.cache_data(show_spinner=False)
def sample_frame() -> pd.DataFrame | None:
    return data.read_csv_robust(SAMPLE_CSV) if SAMPLE_CSV.exists() else None


@st.cache_data(show_spinner=False)
def preset_rows(model_name: str, use_best_file: bool) -> dict[str, dict] | None:
    """Real rows from data/sample/ scored by the active model: top, nearest-threshold, bottom."""
    df = sample_frame()
    if df is None or df.empty:
        return None
    scorer = get_scorer(model_name, use_best_file)
    p = scorer.predict_proba(df)
    idx = {"high": int(np.argmax(p)), "borderline": int(np.argmin(np.abs(p - scorer.threshold))), "low": int(np.argmin(p))}
    return {k: {"row": df.iloc[i].to_dict(), "p": float(p[i])} for k, i in idx.items()}


@st.cache_data(show_spinner=False)
def load_preds(_mtime: float) -> pd.DataFrame:
    return pd.read_csv(PREDS_CSV)


@st.cache_data(show_spinner=False)
def load_profile(_mtime: float) -> dict:
    return json.loads(PROFILE_JSON.read_text())


def chart_fig(ncols: int = 1, width: float = 6.0, height: float = 3.4):
    """Matplotlib figure styled to match the app's light theme."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols, height), squeeze=False)
    fig.patch.set_facecolor("#FFFFFF")
    for ax in axes[0]:
        ax.set_facecolor("#FFFFFF")
        ax.tick_params(colors="#475569", labelsize=8)
        ax.xaxis.label.set_color("#475569")
        ax.yaxis.label.set_color("#475569")
        ax.title.set_color("#0F172A")
        for sp in ax.spines.values():
            sp.set_color(LINE)
        ax.grid(color="#EEF2F7", lw=0.8)
    return fig, axes[0]


def tile(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi"><div class="lbl">{html.escape(label)}</div><div class="v">{html.escape(value)}</div><div class="s">{html.escape(sub) or "&nbsp;"}</div></div>'


def na_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Show missing values as 'N/A' rather than None/NaN."""
    return df.astype(object).where(df.notna(), "N/A")


# --------------------------------------------------------------------------- feature spec
def feature_spec(scorer: LeadScorer) -> dict:
    """Input fields + dropdown options, read from the fitted preprocessor (no hard-coded columns)."""
    cat_cols = list(scorer.pre.transformers_[1][2])
    cats = scorer.pre.named_transformers_["cat"].named_steps["onehot"].categories_
    options = {c: [NOT_PROVIDED] + sorted(str(v) for v in vals if v != data.MISSING_TOKEN) for c, vals in zip(cat_cols, cats)}
    return {"numeric": list(scorer.numeric_cols), "options": options}


def apply_preset(kind: str, model_name: str, use_best: bool, spec: dict) -> None:
    """Callback: copy a real sample row into the widget state."""
    rows = preset_rows(model_name, use_best)
    if not rows:
        return
    row = rows[kind]["row"]
    for c in spec["numeric"]:
        v = pd.to_numeric(pd.Series([row.get(c)]), errors="coerce").iloc[0]
        st.session_state[f"in_{c}"] = 0.0 if pd.isna(v) else float(v)
    st.session_state["asym_on"] = all(pd.notna(pd.to_numeric(pd.Series([row.get(c)]), errors="coerce").iloc[0]) for c in ASYM_SCORES if c in spec["numeric"])
    for c, opts in spec["options"].items():
        v = row.get(c)
        v = NOT_PROVIDED if (pd.isna(v) or v in data.PLACEHOLDER_VALUES or str(v) not in opts) else str(v)
        st.session_state[f"in_{c}"] = v


def collect_lead(spec: dict) -> dict:
    lead = {}
    for c in spec["numeric"]:
        lead[c] = None if (c in ASYM_SCORES and not st.session_state.get("asym_on", False)) else st.session_state[f"in_{c}"]
    for c in spec["options"]:
        v = st.session_state[f"in_{c}"]
        lead[c] = None if v == NOT_PROVIDED else v
    return lead


def render_field(c: str, spec: dict) -> None:
    key = f"in_{c}"
    if c in spec["numeric"]:
        is_asym = c in ASYM_SCORES
        step = 1.0 if c != "Total Time Spent on Website" else 10.0
        st.number_input(c, min_value=0.0, step=step, format="%.1f" if c == "Page Views Per Visit" else "%.0f",
                        key=key, disabled=is_asym and not st.session_state.get("asym_on", False))
    elif c in spec["options"]:
        st.selectbox(c, spec["options"][c], key=key)


# --------------------------------------------------------------------------- header
results = load_results(RESULTS_JSON.stat().st_mtime) if RESULTS_JSON.exists() else None
if results is None:
    st.error("artifacts/results.json not found. Run `python -m src.train` then `python -m src.evaluate` first.")
    st.stop()

best_name = results["best_model"]
title_col, model_col = st.columns([2.2, 1.2], gap="large", vertical_alignment="center")
title_col.markdown('<div class="lp-title">⚡ LeadPulse <span>AI</span></div>'
                   '<div class="lp-sub">Predict which sales leads are likely to convert, using neural networks (TensorFlow / Keras).</div>',
                   unsafe_allow_html=True)
choice = model_col.selectbox(
    "Active model (used in every tab)", list(DISPLAY_NAMES), index=list(DISPLAY_NAMES).index(best_name),
    format_func=lambda n: DISPLAY_NAMES[n] + ("  ★ best" if n == best_name else ""),
)
use_best_file = choice == best_name
scorer = get_scorer(choice, use_best_file)
spec = feature_spec(scorer)
n_params = int(scorer.model.count_params())
size_mb = scorer.model_path.stat().st_size / 1e6

if "init" not in st.session_state:  # start the form from the borderline sample lead
    st.session_state["init"] = True
    for c in spec["numeric"]:
        st.session_state[f"in_{c}"] = 0.0
    for c, o in spec["options"].items():
        st.session_state[f"in_{c}"] = NOT_PROVIDED
    st.session_state["asym_on"] = False
    apply_preset("borderline", choice, use_best_file, spec)

ev = results.get("evaluation")  # None until `python -m src.evaluate` has run
# st.tabs() is stateless: any widget interaction reruns the script and the browser can snap back to the
# first tab. A keyed radio keeps the selected page in session_state, so reruns stay on the current page.
PAGES = ["🏠 Overview", "🎯 Score a Lead", "📊 Compare Models", "🧰 Batch & ROI", "💬 Lead Agent", "🔬 Advanced"]
# Streamlit drops the state of widgets that were not rendered in a run; re-assigning keeps form values
# and settings alive while the user is on another page.
for _k in [k for k in st.session_state if k.startswith(("in_", "wi_", "roi_")) or k == "asym_on"]:
    st.session_state[_k] = st.session_state[_k]
page = st.radio("Page", PAGES, horizontal=True, key="page", label_visibility="collapsed")

# --------------------------------------------------------------------------- tab 1: overview
if page == PAGES[0]:
    sizes = results.get("split_sizes", {})
    total = sum(sizes.values())
    st.markdown("### What does this project do?")
    st.markdown(
        "A sales team has far more leads than it can call. This app uses **neural networks** to estimate, for each lead, "
        "the **probability that the lead will convert into a customer**, so the team can contact the best leads first. "
        f"The models were trained on the *Leads X Education* dataset"
        + (f" ({total:,} leads: {sizes.get('train', 0):,} train / {sizes.get('val', 0):,} validation / {sizes.get('test', 0):,} test)." if total else "."))
    st.markdown("### How good is the best model?")
    if not ev or best_name not in ev:
        st.warning(NA_MSG)
    else:
        mb = ev[best_name]["at_val_tuned_threshold"]
        k = st.columns(4)
        for col, (lab, val, sub) in zip(k, [
            ("Best model", DISPLAY_NAMES[best_name], "picked on the validation split"),
            ("ROC-AUC", f"{ev[best_name]['roc_auc']:.3f}", "1.0 = perfect ranking, 0.5 = guessing"),
            ("Precision", f"{mb['precision']:.3f}", f"of leads flagged, {mb['precision'] * 100:.1f}% really convert"),
            ("Recall", f"{mb['recall']:.3f}", f"finds {mb['recall'] * 100:.1f}% of all leads that convert"),
        ]):
            col.markdown(tile(lab, val, sub), unsafe_allow_html=True)
        st.caption(f"Measured on the held-out test split (n = {ev.get('_meta', {}).get('n_test', '?')}), "
                   "using the decision threshold chosen on the validation split. One seed and one split.")
    st.markdown("### How to use this app")
    s1, s2, s3, s4 = st.columns(4)
    for col, (n, t, d) in zip((s1, s2, s3, s4), [
        ("1", "Score a Lead", "Load an example lead, change a few fields and watch the probability move."),
        ("2", "Compare Models", "See how the three neural networks (ANN, CNN, Bi-LSTM) compare."),
        ("3", "Batch & ROI", "Score a whole CSV and see how many leads sales should contact to make money."),
        ("4", "Advanced", "Technical checks: drift, calibration, model size and speed."),
    ]):
        col.markdown(f'<div class="step"><b>Step {n} · {t}</b><div class="mut" style="margin-top:6px">{d}</div></div>', unsafe_allow_html=True)
    with st.expander("What do these words mean?"):
        st.markdown(
            "- **Probability** - the model's score from 0 to 100% for how likely a lead is to convert.\n"
            "- **Threshold** - the cut-off score. Leads at or above it are treated as *worth contacting*.\n"
            "- **Precision** - of the leads we flag, how many really convert (high = few wasted calls).\n"
            "- **Recall** - of all the leads that convert, how many we manage to flag (high = few missed customers).\n"
            "- **F1** - one number that balances precision and recall.\n"
            "- **ROC-AUC** - how well the model ranks converters above non-converters, independent of any threshold.")

# --------------------------------------------------------------------------- tab 2: score a lead
if page == PAGES[1]:
    left, right = st.columns([1.1, 1.0], gap="large")
    with left:
        st.markdown("#### 1 · Describe a lead")
        have = preset_rows(choice, use_best_file) is not None
        b1, b2, b3 = st.columns(3)
        for col, kind, label in ((b1, "high", "Example: strong lead"), (b2, "borderline", "Example: borderline lead"), (b3, "low", "Example: weak lead")):
            col.button(label, key=f"btn_{kind}", use_container_width=True, disabled=not have,
                       on_click=apply_preset, args=(kind, choice, use_best_file, spec))
        st.caption("Examples are real rows from data/sample/, picked by the active model's score "
                   "(highest, nearest its threshold, lowest). Some may have been in the training split."
                   if have else "data/sample/ CSV not found - example buttons are disabled.")
        key_cols = [c for c in KEY_FIELDS if c in spec["numeric"] or c in spec["options"]]
        grid = st.columns(2)
        for i, c in enumerate(key_cols):
            with grid[i % 2]:
                render_field(c, spec)
        with st.expander("More fields (optional)"):
            st.checkbox("Asymmetrique scores available", key="asym_on")
            shown = set(key_cols)
            for group, cols in FEATURE_GROUPS.items():
                cols = [c for c in cols if (c in spec["numeric"] or c in spec["options"]) and c not in shown]
                if not cols:
                    continue
                shown.update(cols)
                st.markdown(f"**{group}**")
                grid = st.columns(2)
                for i, c in enumerate(cols):
                    with grid[i % 2]:
                        render_field(c, spec)
            extra = [c for c in list(spec["numeric"]) + list(spec["options"]) if c not in shown]
            if extra:
                st.markdown("**Other**")
                for c in extra:
                    render_field(c, spec)

    with right:
        st.markdown("#### 2 · Prediction")
        lead = collect_lead(spec)
        t0 = time.perf_counter()
        res = scorer.score_one(lead)
        latency_ms = (time.perf_counter() - t0) * 1000
        p, thr = float(res["probability"]), float(res["threshold"])
        label, color, action = TIERS[tier_of(p, thr)]
        h(f"""
        <div class="card">
          <div class="lbl">Chance this lead converts</div>
          <div class="big" style="color:{color}">{p * 100:.1f}<span style="font-size:1.6rem;color:var(--mut)">%</span></div>
          <div class="gauge"><div class="fill" style="width:{p * 100:.1f}%;background:{color}"></div>
            <div class="tick" style="left:{thr * 100:.1f}%"></div><div class="tl" style="left:{thr * 100:.1f}%">cut-off {thr * 100:.1f}%</div></div>
          <span class="badge" style="color:{color};border-color:{color};background:{color}14">{label}</span>
          <div class="mut" style="margin-top:12px"><b style="color:var(--txt)">Recommended action:</b> {action}</div>
        </div>
        """)
        comp = float(scorer.completeness(lead).iloc[0])
        st.caption(f"{comp:.0f}% of the model's fields are filled in. Missing fields are not guessed, so fill in more for a more reliable score. "
                   "The score is the model's probability, not a calibrated conversion rate.")
        play = outreach_playbook(p, tier_of(p, thr), comp, lead)
        li = lambda items: "".join(f"<li>{html.escape(x)}</li>" for x in items) or "<li>none</li>"
        with st.expander("Suggested outreach (rule-based, not validated)"):
            h(f"""
            <div style="font-weight:700;color:{color};margin-bottom:8px">{html.escape(play["priority"])}</div>
            <div class="lbl">Contact angle</div><ul class="mut" style="margin:0 0 8px 18px;padding:0">{li(play["contact_angle"])}</ul>
            <div class="lbl">Verify before outreach</div><ul class="mut" style="margin:0 0 0 18px;padding:0">{li(play["verify_fields"])}</ul>
            """)
            if play["sparsity_warning"]:
                st.warning(play["sparsity_warning"])

    # ---- What-If: change one attribute at a time, re-score with the saved model ----
    st.markdown("#### 3 · Why this score?")
    st.caption("Each bar changes ONE attribute of the lead above and re-scores it. Green = the score goes up, red = it goes down. "
               "This shows patterns the model learned, not proven causes.")
    default_feats = [f for f in ("Last Activity", "Lead Source", "Lead Origin", "What is your current occupation",
                                 "TotalVisits", "Total Time Spent on Website", "Page Views Per Visit") if f in scorer.feature_cols]
    with st.expander("Choose what to test"):
        wc1, wc2 = st.columns([3, 2])
        feats = wc1.multiselect("Attributes to change", scorer.feature_cols, default=default_feats, key="wi_feats")
        pcts = wc2.multiselect("Numeric change (%)", [-50, -20, -10, 10, 20, 50, 100], default=[-50, -20, 20, 50], key="wi_pcts")
    wi = scorer.what_if(lead, numeric_pct=pcts, features=feats)
    if wi.empty:
        st.info("Nothing to test: numeric fields left empty are not guessed, and no attributes are selected.")
    else:
        top = wi.head(10).iloc[::-1]
        fig, (ax,) = chart_fig(1, 8.0, 0.36 * len(top) + 1.2)
        ax.barh([f"{a}: {b} → {c}"[:60] for a, b, c in zip(top["feature"], top["baseline_value"], top["new_value"])],
                top["delta_prob"] * 100, color=np.where(top["delta_prob"] >= 0, GREEN, RED))
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("Change in conversion chance (percentage points)")
        ax.tick_params(axis="y", labelsize=8)
        st.pyplot(fig, clear_figure=True)
        with st.expander("Show the full table"):
            shown_wi = wi.rename(columns={"delta_prob": "change in score"})
            shown_wi = shown_wi.assign(baseline_value=shown_wi["baseline_value"].astype(str), new_value=shown_wi["new_value"].astype(str))
            st.dataframe(shown_wi.style.format({"baseline_prob": "{:.4f}", "perturbed_prob": "{:.4f}", "change in score": "{:+.4f}"}),
                         use_container_width=True, height=330, hide_index=True)

# --------------------------------------------------------------------------- tab 3: compare models
if page == PAGES[2]:
    st.markdown("#### Three neural networks, one dataset")
    st.markdown(
        "- **Dense ANN** reads each lead as a row of numbers (numeric fields scaled, categories one-hot encoded).\n"
        "- **1D-CNN** and **Bi-LSTM** read each lead written out as a short text and learn from the word patterns.\n"
        "- All three are built with `tf.keras.Sequential` (see `src/models.py`).")
    if not ev:
        st.warning("No evaluation block in results.json - run `python -m src.evaluate`.")
    else:
        rows = []
        for n in DISPLAY_NAMES:
            if n not in ev:
                continue
            m, c = ev[n]["at_val_tuned_threshold"], results["candidates"][n]
            rows.append({"Model": DISPLAY_NAMES[n] + (" ★" if n == best_name else ""), "Precision": m["precision"], "Recall": m["recall"],
                         "F1": m["f1"], "ROC-AUC": ev[n]["roc_auc"], "Params": c["params"],
                         "Speed (ms per lead)": ev[n]["latency"]["single_ms_per_sample_mean"], "File size (MB)": c["model_file_mb"]})
        bench = pd.DataFrame(rows).set_index("Model")
        hi, lo = ["Precision", "Recall", "F1", "ROC-AUC"], ["Params", "Speed (ms per lead)", "File size (MB)"]
        st.markdown("#### Results on the test split")
        st.dataframe(bench.style.highlight_max(subset=hi, color="#D1FAE5").highlight_min(subset=lo, color="#DBEAFE")
                     .format({**{c: "{:.4f}" for c in hi}, "Params": "{:,}", "Speed (ms per lead)": "{:.2f}", "File size (MB)": "{:.3f}"}),
                     use_container_width=True)
        meta = ev.get("_meta", {})
        st.caption(f"★ = best model, chosen on the validation split. Green = best quality, blue = cheapest. n_test = {meta.get('n_test', '?')}; "
                   "precision / recall / F1 use each model's validation-tuned threshold. Speed = one lead end-to-end (preprocessing + model). Single seed and split.")

        names = [n for n in DISPLAY_NAMES if n in ev]
        best_auc = max(names, key=lambda n: ev[n]["roc_auc"])
        best_rec = max(names, key=lambda n: ev[n]["at_val_tuned_threshold"]["recall"])
        best_prec = max(names, key=lambda n: ev[n]["at_val_tuned_threshold"]["precision"])
        fastest = min(names, key=lambda n: ev[n]["latency"]["single_ms_per_sample_mean"])
        slowest = max(names, key=lambda n: ev[n]["latency"]["single_ms_per_sample_mean"])
        lat = lambda n: ev[n]["latency"]["single_ms_per_sample_mean"]
        g = lambda n, k: ev[n]["at_val_tuned_threshold"][k]
        st.markdown("#### What to take away")
        st.markdown(f"""
- **Accuracy:** **{DISPLAY_NAMES[best_auc]}** ranks leads best (ROC-AUC {ev[best_auc]['roc_auc']:.4f}). The gaps between models are small and come from a single seed / split.
- **Catching converters vs. avoiding wasted calls:** **{DISPLAY_NAMES[best_rec]}** finds the most converters (recall {g(best_rec, 'recall'):.3f}); **{DISPLAY_NAMES[best_prec]}** wastes the fewest calls (precision {g(best_prec, 'precision'):.3f}).
- **Speed:** **{DISPLAY_NAMES[fastest]}** is fastest ({lat(fastest):.2f} ms per lead); **{DISPLAY_NAMES[slowest]}** is slowest ({lat(slowest):.1f} ms, about {lat(slowest) / lat(fastest):.0f}× slower).
- Fields that are only known *after* a sales contact (Tags, Lead Quality, Lead Profile, Last Notable Activity) were removed, so the models cannot cheat (see `src/data.py`).
""")
    st.markdown("#### How the models learned")
    st.caption("Training loss and AUC for each model, on the training and validation splits. Curves that stay close together mean little overfitting.")
    if CURVES_PNG.exists():
        st.image(str(CURVES_PNG), use_container_width=True)
    else:
        st.info("artifacts/learning_curves.png not found - run `python -m src.evaluate`.")

# --------------------------------------------------------------------------- tab 4: batch & ROI
if page == PAGES[3]:
    st.markdown("#### 1 · Score many leads at once")
    up = st.file_uploader("Upload a leads CSV (raw Kaggle column names; extra columns are ignored)", type="csv")
    c1, c2 = st.columns([1, 3])
    run_demo = c1.button("Run the demo batch", disabled=sample_frame() is None, use_container_width=True)
    c2.caption("The demo batch is data/sample/ (the first rows of the raw CSV)." if sample_frame() is not None else "data/sample/ CSV not found.")
    records, source = None, ""
    if run_demo:
        records, source = sample_frame().copy(), "data/sample demo batch"
    elif up is not None:
        records, source = data.read_csv_robust(up), up.name
    if records is not None:
        if not set(c.strip() for c in records.columns) & set(scorer.feature_cols):
            st.error("None of the model's expected columns were found in this CSV.")
        else:
            t0 = time.perf_counter()
            scored = scorer.score(records)
            ms_per_lead = (time.perf_counter() - t0) * 1000 / max(len(records), 1)
            ids = records.reset_index(drop=True).filter(items=["Lead Number", "Prospect ID"])
            out = pd.concat([ids, scored.drop(columns=["model", "threshold"])], axis=1)
            thr_b = float(scored["threshold"].iloc[0])
            out["tier"] = [TIERS[tier_of(x, thr_b)][0].split(" — ")[0] for x in out["probability"]]
            out["completeness"] = scorer.completeness(records).to_numpy()
            drift = evaluate.drift_report(load_profile(PROFILE_JSON.stat().st_mtime), scorer.align(records)) if PROFILE_JSON.exists() else None
            st.session_state["batch"] = {"out": out.sort_values("probability", ascending=False).reset_index(drop=True),
                                         "ms": ms_per_lead, "source": source, "model": choice, "drift": drift}
    b = st.session_state.get("batch")
    if b is None:
        st.info("Upload a CSV or run the demo batch to see results.")
    else:
        out = b["out"]
        st.caption(f"Source: {b['source']} · scored with {DISPLAY_NAMES[b['model']]}")
        k = st.columns(4)
        for col, (lab, val, sub) in zip(k, [
            ("Leads scored", f"{len(out):,}", ""),
            ("High-intent leads", f"{int((out['tier'] == 'HIGH INTENT').sum()):,}", f"{(out['tier'] == 'HIGH INTENT').mean() * 100:.1f}% of batch"),
            ("Average chance to convert", f"{out['probability'].mean() * 100:.1f}%", ""),
            ("Speed", f"{b['ms']:.2f} ms/lead", "incl. preprocessing"),
        ]):
            col.markdown(tile(lab, val, sub), unsafe_allow_html=True)
        st.markdown("&nbsp;", unsafe_allow_html=True)
        tier_color = {"HIGH INTENT": GREEN, "NURTURE": AMBER, "LOW FIT": RED}
        styled = (out.style.map(lambda v: f"color:{tier_color.get(v, '')};font-weight:700", subset=["tier"])
                  .format({"probability": "{:.4f}", "score": "{:.1f}"}))
        st.dataframe(styled, use_container_width=True, height=380, hide_index=True)
        st.download_button("Download scored CSV", out.to_csv(index=False).encode(), "scored_leads.csv", "text/csv")

    st.divider()
    st.markdown("#### 2 · How many leads should sales contact? (ROI)")
    st.caption("Contacting a lead costs money; a converted lead earns money. Move the threshold to see the trade-off. "
               "Cost and value are YOUR assumptions, not taken from the dataset.")
    preds = load_preds(PREDS_CSV.stat().st_mtime) if PREDS_CSV.exists() and f"prob_{choice}" in pd.read_csv(PREDS_CSV, nrows=1) else None
    if preds is None:
        st.warning(NA_MSG)
    else:
        r1, r2, r3 = st.columns(3)
        split = r1.radio("Data", ["val", "test"], format_func=lambda s: "Validation (use this to choose)" if s == "val" else "Test (report only)", key="roi_split")
        cost = r2.number_input("Cost to contact one lead", min_value=0.0, value=5.0, step=1.0, key="roi_cost",
                               help="Illustrative placeholder — set your own. Not derived from the dataset.")
        value = r3.number_input("Value of one converted lead", min_value=0.0, value=100.0, step=10.0, key="roi_value",
                                help="Illustrative placeholder — set your own. Not derived from the dataset.")
        c1, c2 = st.columns([1, 2])
        use_cap = c1.checkbox("Limit how many leads can be contacted", key="roi_use_cap")
        cap = c1.number_input("Max leads contacted", min_value=1, value=100, step=10, key="roi_cap", disabled=not use_cap)
        saved_thr = float(scorer.threshold)
        thr = c2.slider("Decision threshold (contact leads scoring above this)", 0.05, 0.95, float(np.clip(round(saved_thr, 2), 0.05, 0.95)), 0.01, key=f"roi_thr_{choice}")
        part = preds[preds["split"] == split]
        y, pr = part["y_true"].to_numpy(), part[f"prob_{choice}"].to_numpy()
        kw = dict(outreach_cost_per_lead=cost, value_per_converted_lead=value, daily_outreach_cap=int(cap) if use_cap else None)
        row = evaluate.threshold_sweep(y, pr, [thr], **kw).iloc[0]
        sweep = evaluate.threshold_sweep(y, pr, np.round(np.arange(0.05, 0.9501, 0.01), 2), **kw)
        best = evaluate.best_net_value_threshold(sweep)
        st.session_state["roi"] = {"sweep": sweep, "thr": thr, "model": choice}  # reused by the Advanced tab
        st.caption(f"{len(part):,} {'validation' if split == 'val' else 'test'} leads, {int(y.sum()):,} converted · "
                   "the cap keeps the top-scored leads.")
        cols = st.columns(5)
        for col, (lab, val, sub) in zip(cols, [
            ("Contacted", f"{int(row.contacted):,}", f"of {len(part):,} leads"),
            ("Precision", f"{row.precision:.3f}", f"{int(row.tp):,} converters reached"),
            ("Recall", f"{row.recall:.3f}", f"{int(row.fn):,} converters missed"),
            ("Wasted contacts", f"{int(row.fp):,}", f"F1 = {row.f1:.3f}"),
            ("Net value", f"{row.net_value:,.0f}", f"revenue {row.expected_revenue:,.0f} − cost {row.outreach_cost:,.0f}"),
        ]):
            col.markdown(tile(lab, val, sub), unsafe_allow_html=True)
        st.markdown("&nbsp;", unsafe_allow_html=True)
        roi_txt = "N/A (no spend)" if pd.isna(row.roi) else f"{row.roi:.2f}×"
        st.markdown(f"**ROI at this threshold:** {roi_txt} · **Best net value on this data:** threshold {best['threshold']:.2f} "
                    f"→ {best['net_value']:,.0f} · **Model's own threshold:** {saved_thr:.3f}")
        fig, (a1,) = chart_fig(1, 8.0, 3.2)
        a1.plot(sweep["threshold"], sweep["net_value"], color=ACCENT)
        a1.axvline(thr, color=AMBER, ls="--", lw=1)
        a1.scatter([best["threshold"]], [best["net_value"]], color=GREEN, zorder=3)
        a1.set_xlabel("threshold")
        a1.set_ylabel("net value")
        a1.set_title("Net value vs. threshold (green dot = best, dashed = your choice)", fontsize=10)
        st.pyplot(fig, clear_figure=True)

# --------------------------------------------------------------------------- tab 5: advanced
# --------------------------------------------------------------------------- tab: lead agent
if page == PAGES[4]:
    from src import agent as lead_agent  # noqa: E402

    cfg, chat_col, inbox_col = st.columns([1, 1.3, 1.3])
    with cfg:
        st.markdown("##### Your business")
        offer = st.text_area("What do you sell?", lead_agent.BusinessProfile.offer, height=90)
        tone = st.text_input("Tone", lead_agent.BusinessProfile.tone)
        provider_name = st.selectbox("LLM provider", ["mock", "gemini", "groq"],
                                     help="mock works offline with no key. gemini/groq need a free API key.")
        api_key = ""
        if provider_name != "mock":
            env_name = f"{provider_name.upper()}_API_KEY"
            try:  # key from .streamlit/secrets.toml (git-ignored); the env variable is read by the provider itself
                api_key = str(st.secrets.get(env_name, ""))
            except Exception:  # no secrets file present
                api_key = ""
            if api_key:
                st.caption(f"Using {env_name} from .streamlit/secrets.toml")
            else:
                api_key = st.text_input(env_name, type="password",
                                        help="Or set it in .streamlit/secrets.toml / as an environment variable.")
        profile = lead_agent.BusinessProfile(offer=offer, tone=tone)

    inbox = lead_agent.LeadInbox()
    provider = lead_agent.get_provider(provider_name, **({"api_key": api_key} if api_key else {}))
    ai_agent = lead_agent.LeadAgent(provider, profile, scorer.category_options())

    with chat_col:
        st.markdown("##### Simulate an inquiry")
        ids = list(inbox.leads)
        labels = {i: f"{inbox.leads[i]['name']} ({inbox.leads[i]['bucket'] or 'new'})" for i in ids}
        pick = st.selectbox("Conversation", ["+ New lead"] + ids, format_func=lambda i: labels.get(i, i))
        if pick == "+ New lead":
            if st.button("Start new conversation"):
                st.session_state["agent_lead"] = inbox.new_lead()
                st.rerun()
            current = st.session_state.get("agent_lead")
        else:
            current = pick
        if current in inbox.leads:
            lead = inbox.leads[current]
            for m in lead["messages"]:
                st.chat_message(m["role"]).write(m["content"])
            if lead["human_replied"]:
                st.warning("You took over this lead. The agent is paused.")
            msg = st.chat_input("Type as the lead...")
            if msg:
                try:
                    lead_agent.handle_message(inbox, current, msg, ai_agent, scorer)
                except Exception as err:  # bad key, quota, network: show it, keep the app alive
                    st.error(f"Agent error: {err}")
                else:
                    st.rerun()

    with inbox_col:
        st.markdown("##### Inbox: talk to the hot ones")
        for bucket, colour in (("Hot", RED), ("Warm", AMBER), ("Cold", ACCENT)):
            rows = inbox.by_bucket()[bucket]
            st.markdown(f"**{bucket}** ({len(rows)})")
            for r in rows:
                with st.expander(f"{r['name']} · {r['score']['probability']:.0%}"
                                 + (" · you replied" if r["human_replied"] else "")):
                    st.caption(f"Input completeness {r['score']['completeness']:.0f}% - chat reveals few fields, "
                               "so the score is indicative only.")
                    st.write({**r["fields"], **{f"signal: {k}": v for k, v in r["signals"].items()}})
                    if not r["human_replied"] and st.button("I replied myself (agent steps back)", key=f"hr_{r['id']}"):
                        inbox.mark_human_replied(r["id"])
                        st.rerun()
        if inbox.by_bucket()["Unscored"]:
            st.caption(f"{len(inbox.by_bucket()['Unscored'])} conversation(s) waiting for a first message.")

if page == PAGES[5]:
    st.info("Technical checks for the curious (and the examiner). You do not need this tab to use the app.")
    ev_all = results.get("evaluation") or {}
    # Only the selected page runs, so nothing computed on the other pages exists here: rebuild it.
    lead = collect_lead(spec)
    t0 = time.perf_counter()
    scorer.score_one(lead)
    latency_ms = (time.perf_counter() - t0) * 1000
    roi = st.session_state.get("roi")
    if roi and roi["model"] != choice:  # curves from another model would mislead
        roi = None

    with st.expander("Active model facts and the text the CNN / Bi-LSTM read"):
        a, bb, cc = st.columns(3)
        a.markdown(tile("Speed", f"{latency_ms:.1f} ms", "1 lead, preprocess + predict"), unsafe_allow_html=True)
        bb.markdown(tile("Parameters", f"{n_params:,}", DISPLAY_NAMES[choice]), unsafe_allow_html=True)
        cc.markdown(tile("File size", f"{size_mb:.2f} MB", scorer.model_path.name), unsafe_allow_html=True)
        st.markdown("&nbsp;", unsafe_allow_html=True)
        text = scorer.serialize(lead)[0]
        pretty = "".join(f"<div>{html.escape(part)}</div>" for part in text.split("; ")) if text else "<i>(all fields missing - empty string)</i>"
        if choice == "ann":
            st.caption(f"The active ANN reads a {scorer.model.input_shape[-1]}-number vector, not text. The text below is what the **CNN and Bi-LSTM** "
                       "would read for the lead on the Score tab (switch the active model to use it).")
        else:
            st.caption("The exact text passed to this model's TextVectorization → Embedding → sequence layers. Empty fields are left out, as in training.")
        h(f'<div class="serial">{pretty}</div>')

    with st.expander("Batch data quality and drift"):
        st.caption("Drift asks: does the uploaded batch look like the data the model was trained on? PSI < 0.10 = stable, 0.10-0.25 = moderate, "
                   "> 0.25 = major (usual rule-of-thumb bands). PSI is noisy on small batches.")
        b = st.session_state.get("batch")
        if b is None:
            st.info("Score a batch on the Batch & ROI tab first.")
        else:
            out, drift = b["out"], b.get("drift")
            n_sparse = int(data.flag_sparse(out["completeness"]).sum())
            k2 = st.columns(4)
            for col, (lab, val, sub) in zip(k2, [
                ("Mean completeness", f"{out['completeness'].mean():.0f}%", "model fields filled in"),
                ("Sparse leads", f"{n_sparse:,}", f"completeness < {data.SPARSE_MIN_COMPLETENESS:.0f}%"),
                ("Missing-value rate", f"{100 - out['completeness'].mean():.1f}%", "average across leads"),
                ("Drifted columns", "N/A" if drift is None else f"{int((drift['status'] == 'major shift').sum())} major / {int((drift['status'] == 'moderate shift').sum())} moderate",
                 "PSI vs. train split" if drift is not None else "no reference_profile.json"),
            ]):
                col.markdown(tile(lab, val, sub), unsafe_allow_html=True)
            st.markdown("&nbsp;", unsafe_allow_html=True)
            if drift is None:
                st.warning(NA_MSG)
            else:
                dcol = {"stable": GREEN, "moderate shift": AMBER, "major shift": RED}
                st.dataframe(drift.style.map(lambda v: f"color:{dcol.get(v, MUTED)};font-weight:700", subset=["status"])
                             .format({c: "{:.3f}" for c in ("ref_missing", "cur_missing", "psi", "l1", "js")} | {"missing_shift": "{:+.3f}", "top_share_delta": "{:+.3f}"},
                                     na_rep="–"), use_container_width=True, height=300, hide_index=True)

    with st.expander("Calibration: can the score be read as a real probability?"):
        st.caption("When the model says 70%, do about 70% of those leads really convert? The closer the line is to the diagonal, the better. "
                   "Brier score and ECE measure the gap (lower is better). Temperature scaling rescales scores afterwards without changing the ranking.")
        cal = ev_all.get(choice, {}).get("calibration")
        if not cal:
            st.warning(NA_MSG)
        else:
            cc = st.columns(4)
            for col, (lab, val, sub) in zip(cc, [
                ("Brier score", f"{cal['brier_uncalibrated']:.4f}", "uncalibrated (lower is better)"),
                ("Brier, temp-scaled", f"{cal['brier_temperature_scaled']:.4f}", f"T = {cal['temperature']:.3f} fitted on validation"),
                ("ECE", f"{cal['ece_uncalibrated']:.4f}", f"scaled: {cal['ece_temperature_scaled']:.4f}"),
                ("F1 threshold (val)", f"{cal['val_f1_threshold_uncalibrated']:.3f}", f"scaled: {cal['val_f1_threshold_temperature_scaled']:.3f}"),
            ]):
                col.markdown(tile(lab, val, sub), unsafe_allow_html=True)
            st.markdown("&nbsp;", unsafe_allow_html=True)
            rel_a, rel_b = pd.DataFrame(cal["reliability_uncalibrated"]), pd.DataFrame(cal["reliability_temperature_scaled"])
            fig, (ax,) = chart_fig(1, 5.2, 3.6)
            ax.plot([0, 1], [0, 1], color="#94A3B8", ls=":", label="perfect")
            for rel, lab, c in ((rel_a, "uncalibrated", ACCENT), (rel_b, "temperature-scaled", AMBER)):
                ok = rel["count"] > 0
                ax.plot(rel.loc[ok, "mean_predicted"], rel.loc[ok, "empirical_rate"], marker="o", ms=4, color=c, label=lab)
            ax.set_xlabel("mean predicted probability")
            ax.set_ylabel("observed conversion rate")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.legend(fontsize=7, facecolor="#FFFFFF", labelcolor="#0F172A", edgecolor=LINE)
            g1, g2 = st.columns([1, 1], gap="large")
            g1.pyplot(fig, clear_figure=True)
            g2.dataframe(na_frame(rel_a.rename(columns={"mean_predicted": "mean predicted", "empirical_rate": "observed rate"})
                                  .assign(**{"mean predicted": lambda d: d["mean predicted"].round(3), "observed rate": lambda d: d["observed rate"].round(3)})),
                         use_container_width=True, hide_index=True, height=300)
            st.caption("Reliability needs labels, so it uses the held-out test split (active model), not the uploaded batch.")

    with st.expander("Model footprint and latency"):
        foot = evaluate.model_footprint(results, ARTIFACTS)
        foot["under_limit"] = foot["under_limit"].map({True: f"yes (≤ {models.MAX_ARTIFACT_MB} MB)", False: "NO"})
        st.dataframe(na_frame(foot.rename(columns={"file_mb": "file MB", "under_limit": "within limit", "train_seconds": "train s",
                                                   "single_ms": "single-lead ms", "batched_ms": "batched ms/lead", "batch_ms": "batched ms/lead"})),
                     use_container_width=True, hide_index=True)
        st.caption("File size is read from artifacts/models/; params and training time from results.json; latency from src.evaluate (needs `evaluate` to have run).")

    with st.expander("Threshold curves and the full threshold table"):
        if roi is None:
            st.info("Open the Batch & ROI tab first (with the current model) to build the curves.")
        else:
            sweep, thr = roi["sweep"], roi["thr"]
            st.caption("Raising the threshold flags fewer leads: precision usually rises and recall falls. Dashed line = the threshold chosen on the Batch & ROI tab.")
            fig, (a2,) = chart_fig(1, 8.0, 3.2)
            for k_, c in (("precision", GREEN), ("recall", RED), ("f1", ACCENT)):
                a2.plot(sweep["threshold"], sweep[k_], color=c, label=k_)
            a2.axvline(thr, color=AMBER, ls="--", lw=1)
            a2.set_xlabel("threshold")
            a2.set_title("Precision / recall / F1", fontsize=10)
            a2.legend(fontsize=7, facecolor="#FFFFFF", labelcolor="#0F172A", edgecolor=LINE)
            st.pyplot(fig, clear_figure=True)
            st.dataframe(sweep.style.format({c: "{:.3f}" for c in ("precision", "recall", "f1", "roi")} | {"net_value": "{:,.0f}"}),
                         use_container_width=True, hide_index=True)
