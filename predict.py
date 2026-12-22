"""Score new, unseen leads with a saved model.

Python / notebook:
    from src.predict import LeadScorer
    scorer = LeadScorer()                      # best model from artifacts/results.json
    scorer.score_one({"Lead Origin": "Landing Page Submission", "TotalVisits": 5,
                      "Total Time Spent on Website": 900})
    scorer.score(df_of_leads)                  # DataFrame in -> DataFrame out

CLI (run from the project root):
    .venv/bin/python -m src.predict --json '{"Lead Origin": "API", "TotalVisits": 3}'
    .venv/bin/python -m src.predict --file new_leads.csv            # or .json
    .venv/bin/python -m src.predict --file leads.csv --model cnn --out scored.csv

Input rows use the raw column names of the Kaggle CSV. Missing fields are fine
(treated as unknown, exactly as in training); columns the model does not use
(e.g. Prospect ID, Tags, Lead Quality) are ignored. "Select" counts as missing.

Extras: ``scorer.what_if(lead)`` (one-feature-at-a-time probability deltas),
``scorer.completeness(leads)``, ``outreach_playbook(prob, tier, completeness, lead)``;
CLI flags ``--what-if`` / ``--playbook`` apply to the first lead.

Output per lead: ``score`` (0-100, = P(convert) * 100) and ``decision``
("qualified" / "not qualified") using the model's validation-tuned threshold
from results.json (0.5 if no evaluation has been run).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Mapping

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from src import data, models

ARTIFACTS = data.ROOT / "artifacts"
# Stored as int64 in the raw CSV, so training text has "1283", not "1283.0". The
# vectorizer strips "." so a float here would become a different token ("12830").
INT_COLS = ("Total Time Spent on Website",)


# ---------------------------------------------------------------------------
# Routing tiers. A DISPLAY rule, not validated on data: "high" = P >= the model's
# validation-tuned threshold; "nurture" = between NURTURE_FRACTION * threshold and it.
# ---------------------------------------------------------------------------
NURTURE_FRACTION = 0.5
TIER_LABELS = {"high": "High Intent", "nurture": "Nurture", "low": "Low Fit"}


def tier_of(p: float, threshold: float) -> str:
    """Tier key ("high" / "nurture" / "low") for probability ``p`` given the model threshold."""
    return "high" if p >= threshold else ("nurture" if p >= NURTURE_FRACTION * threshold else "low")


class LeadScorer:
    """Loads one saved model (+ preprocessor for the ANN) and scores raw lead records."""

    def __init__(self, model_name: str | None = None, artifacts_dir: Path = ARTIFACTS):
        results_path = Path(artifacts_dir) / "results.json"
        results = json.loads(results_path.read_text()) if results_path.exists() else {}
        self.name = model_name or results.get("best_model", "ann")
        if self.name not in ("ann", "cnn", "bilstm"):
            raise ValueError(f"model must be ann, cnn or bilstm, got {self.name!r}")

        best_path = Path(artifacts_dir) / "best_model.keras"
        cand_path = Path(artifacts_dir) / "models" / f"{self.name}.keras"
        use_best = model_name is None and best_path.exists()
        self.model_path = best_path if use_best else cand_path
        self.model = tf.keras.models.load_model(self.model_path)

        self.pre = joblib.load(Path(artifacts_dir) / "preprocessor.joblib")
        self.feature_cols = list(self.pre.feature_names_in_)  # the model's input fields
        self.numeric_cols = list(self.pre.transformers_[0][2])
        evaluation = results.get("evaluation", {}).get(self.name, {})
        self.threshold = evaluation.get("at_val_tuned_threshold", {}).get("threshold", 0.5)

    # ---- preparation -------------------------------------------------
    def _prepare(self, leads: pd.DataFrame | Mapping | Iterable[Mapping]) -> pd.DataFrame:
        """Align raw records to the training feature columns."""
        if isinstance(leads, Mapping):
            leads = [leads]
        df = leads.copy() if isinstance(leads, pd.DataFrame) else pd.DataFrame(list(leads))
        df.columns = [str(c).strip() for c in df.columns]
        df = df.mask(df.isin(data.PLACEHOLDER_VALUES))
        if not set(df.columns) & set(self.feature_cols):
            print(f"WARNING: none of the expected columns found; every field will be treated as missing. "
                  f"Expected e.g. {self.feature_cols[:5]}", file=sys.stderr)
        X = df.reindex(columns=self.feature_cols)
        for c in self.numeric_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        # None / JSON null must become NaN: the imputer only recognises NaN as missing,
        # and a stray None would otherwise be encoded as an all-zero "unknown" category.
        for c in X.columns.difference(self.numeric_cols):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        return X

    def align(self, leads) -> pd.DataFrame:
        """Public view of the cleaned, model-aligned input (used for drift checks)."""
        return self._prepare(leads)

    @staticmethod
    def _text_view(X: pd.DataFrame) -> pd.DataFrame:
        """Format integer-typed columns as ints so text matches the training strings."""
        X = X.copy()
        for c in INT_COLS:
            if c in X:
                X[c] = X[c].map(lambda v: int(v) if pd.notna(v) else v).astype(object)
        return X

    def serialize(self, leads) -> list[str]:
        """The exact text strings the CNN / Bi-LSTM models receive for these leads."""
        return data.serialize_leads(self._text_view(self._prepare(leads)))

    # ---- scoring -----------------------------------------------------
    def predict_proba(self, leads) -> np.ndarray:
        X = self._prepare(leads)
        x = self.pre.transform(X) if self.name == "ann" else models.to_text_input(data.serialize_leads(self._text_view(X)))
        return self.model.predict(x, batch_size=256, verbose=0).ravel()

    def completeness(self, leads) -> pd.Series:
        """Input completeness (0-100): percent of the model's input fields that are known per lead."""
        return data.completeness_score(self._prepare(leads), self.feature_cols)

    def score(self, leads, with_context: bool = False) -> pd.DataFrame:
        """Return a DataFrame with probability, 0-100 score and decision per lead.

        ``with_context=True`` appends ``tier`` (High Intent / Nurture / Low Fit) and
        ``completeness``; the default columns are unchanged.
        """
        p = self.predict_proba(leads).astype(np.float64)
        out = pd.DataFrame(
            {
                "probability": np.round(p, 4),
                "score": np.round(p * 100, 1),
                "decision": np.where(p >= self.threshold, "qualified", "not qualified"),
                "threshold": round(float(self.threshold), 4),
                "model": self.name,
            }
        )
        if with_context:
            out["tier"] = [TIER_LABELS[tier_of(x, self.threshold)] for x in p]
            out["completeness"] = self.completeness(leads).to_numpy()
        return out

    def score_one(self, lead: Mapping) -> dict:
        return self.score(lead).iloc[0].to_dict()

    # ---- what-if ------------------------------------------------------
    def category_options(self) -> dict[str, list[str]]:
        """Real category values seen in training, per categorical input column."""
        cat_cols = list(self.pre.transformers_[1][2])
        cats = self.pre.named_transformers_["cat"].named_steps["onehot"].categories_
        return {c: [v for v in vals if v != data.MISSING_TOKEN] for c, vals in zip(cat_cols, cats)}

    def what_if(
        self,
        lead: Mapping,
        numeric_pct: Iterable[float] = (-50, -20, 20, 50),
        features: Iterable[str] | None = None,
        max_categories: int | None = None,
    ) -> pd.DataFrame:
        """Change ONE feature at a time, re-score with the saved model, report the probability change.

        Numeric features are scaled by each percentage in ``numeric_pct`` (known values only; a
        missing value is left alone, never guessed; counts are floored at 0 and ``INT_COLS`` are
        rounded to ints). Categorical features are swapped for each other value seen in training
        (``max_categories`` keeps the first N alphabetically). All variants are scored in a single
        batch. Returns one row per variant, largest |delta_prob| first:
        feature, baseline_value, new_value, baseline_prob, perturbed_prob, delta_prob.
        """
        base = self._prepare(lead).iloc[0]
        options = self.category_options()
        wanted = list(features) if features is not None else self.feature_cols
        variants: list[tuple[str, object, object, pd.Series]] = []
        for f in wanted:
            if f not in self.feature_cols or pd.isna(base[f]):
                continue
            if f in self.numeric_cols:
                seen = set()
                for pct in numeric_pct:
                    new = max(float(base[f]) * (1 + pct / 100.0), 0.0)
                    new = float(round(new)) if f in INT_COLS else round(new, 2)
                    if new == base[f] or new in seen:
                        continue
                    seen.add(new)
                    variants.append((f, base[f], new, base.copy()))
                    variants[-1][3][f] = new
            else:
                alts = [v for v in options.get(f, []) if v != base[f]]
                for v in alts[:max_categories]:
                    variants.append((f, base[f], v, base.copy()))
                    variants[-1][3][f] = v
        if not variants:
            return pd.DataFrame(columns=["feature", "baseline_value", "new_value",
                                         "baseline_prob", "perturbed_prob", "delta_prob"])
        frame = pd.DataFrame([base] + [v[3] for v in variants])
        probs = self.predict_proba(frame).astype(np.float64)
        out = pd.DataFrame({
            "feature": [v[0] for v in variants],
            "baseline_value": [v[1] for v in variants],
            "new_value": [v[2] for v in variants],
            "baseline_prob": probs[0],
            "perturbed_prob": probs[1:],
        })
        out["delta_prob"] = out["perturbed_prob"] - out["baseline_prob"]
        return out.reindex(out["delta_prob"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Outreach playbook: transparent if/then rules over the lead's own fields.
# A heuristic aid, NOT validated against outcomes and NOT model-generated text.
# ---------------------------------------------------------------------------
_ACTIVITY_ANGLE = {
    "Email Bounced": "Email address likely invalid: reach out by phone or SMS instead.",
    "Email Opened": "Follow up on the email they opened.",
    "Email Link Clicked": "Follow up on the link they clicked in your email.",
    "SMS Sent": "Continue the SMS conversation.",
    "Olark Chat Conversation": "Continue from their chat conversation and reference what they asked.",
    "Page Visited on Website": "Reference the pages they browsed and offer help choosing a course.",
    "Form Submitted on Website": "Acknowledge the form they submitted.",
    "Converted to Lead": "Acknowledge the form they submitted.",
    "Had a Phone Conversation": "Pick up from the previous phone conversation.",
    "Unsubscribed": "They unsubscribed from email: do not email; use another channel only if permitted.",
    "Email Marked Spam": "They marked email as spam: avoid email; use another channel only if permitted.",
    "Unreachable": "Previously unreachable: try a different channel or time of day.",
}
_PRIORITY = {"high": "P1 - contact first", "nurture": "P2 - automated follow-up, re-score on new activity",
             "low": "P3 - low-touch list, avoid rep time"}
# Fields worth confirming on first contact if the lead left them blank.
_VERIFY_IF_MISSING = ("What is your current occupation", "Specialization", "Country", "City",
                      "What matters most to you in choosing a course", "Lead Source")


def _known(v) -> bool:
    return v is not None and not pd.isna(v) and v not in data.PLACEHOLDER_VALUES


def outreach_playbook(prob: float, tier: str, completeness: float, lead: Mapping,
                      sparse_below: float = data.SPARSE_MIN_COMPLETENESS) -> dict:
    """Rule-based outreach recommendation for one scored lead.

    ``tier`` is a key ("high" / "nurture" / "low") or a label ("High Intent" ...). Returns
    ``priority``, ``contact_angle`` (list of strings), ``verify_fields`` (list) and
    ``sparsity_warning`` (str or None). Every string comes from a fixed rule keyed on the
    lead's recorded values; nothing is generated or claimed about conversion odds beyond
    the model probability passed in.
    """
    key = next((k for k, lab in TIER_LABELS.items() if tier in (k, lab)), None)
    if key is None:
        raise ValueError(f"unknown tier {tier!r}")
    get = lambda c: lead.get(c) if _known(lead.get(c)) else None
    angle: list[str] = []
    if get("Last Activity") in _ACTIVITY_ANGLE:
        angle.append(_ACTIVITY_ANGLE[get("Last Activity")])
    if get("Lead Source") in ("Reference", "Referral Sites", "Welingak Website"):
        angle.append(f"Lead arrived via {get('Lead Source')}: mention the referral when you open.")
    if get("What matters most to you in choosing a course"):
        angle.append(f"Lead with their stated priority: {get('What matters most to you in choosing a course')}.")
    if get("Lead Origin") in ("Landing Page Submission", "Lead Add Form"):
        angle.append("They filled in a form themselves: reference their submission.")
    if not angle:
        angle.append("Little context on file: open with a short discovery question about their goals.")
    verify = [c for c in _VERIFY_IF_MISSING if not get(c)]
    if get("Last Activity") == "Email Bounced":
        verify.insert(0, "Email address (last email bounced)")
    if get("Do Not Email") == "Yes":
        angle.append("Marked Do Not Email: use phone or SMS only.")
    warn = (f"Only {completeness:.0f}% of key fields are filled in (below {sparse_below:.0f}%): the score is "
            "based on little information; verify details before outreach.") if completeness < sparse_below else None
    return {"priority": _PRIORITY[key], "tier": TIER_LABELS[key], "probability": round(float(prob), 4),
            "contact_angle": angle, "verify_fields": verify, "sparsity_warning": warn}


def _load_records(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text())
        return pd.DataFrame(obj if isinstance(obj, list) else [obj])
    return data.read_csv_robust(p)


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description="Score new leads with the saved model.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--json", help='one lead (or a list) as JSON, e.g. \'{"Lead Origin": "API"}\'')
    src.add_argument("--file", help="CSV or JSON file of leads")
    ap.add_argument("--model", choices=["ann", "cnn", "bilstm"], help="default: best model from results.json")
    ap.add_argument("--out", help="optional CSV path for the scored output")
    ap.add_argument("--what-if", action="store_true", help="also show per-feature probability changes for the first lead")
    ap.add_argument("--playbook", action="store_true", help="also print the outreach playbook for the first lead")
    args = ap.parse_args(argv)

    records = pd.DataFrame(json.loads(args.json) if args.json.lstrip().startswith("[") else [json.loads(args.json)]) \
        if args.json else _load_records(args.file)
    scorer = LeadScorer(args.model)
    scored = scorer.score(records)
    out = pd.concat([records.reset_index(drop=True).filter(items=["Lead Number", "Prospect ID"]), scored], axis=1)
    print(out.to_string(index=False))
    first = records.iloc[0].to_dict()
    if args.playbook:
        p0 = float(scored["probability"].iloc[0])
        print("\nOutreach playbook (rule-based heuristic, not validated):")
        print(json.dumps(outreach_playbook(p0, tier_of(p0, scorer.threshold), float(scorer.completeness(records).iloc[0]), first), indent=2))
    if args.what_if:
        print("\nWhat-if (one feature changed at a time, lead #1):")
        print(scorer.what_if(first).round(4).to_string(index=False))
    if args.out:
        out.to_csv(args.out, index=False)
    return out


if __name__ == "__main__":
    main()
