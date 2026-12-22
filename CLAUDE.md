# CLAUDE.md — Lead Intent Scorer (AI335 CCP + AI335L Lab Project)

Automated Lead Qualification & Outreach Intent Scorer on the Kaggle *Leads X Education* dataset
(`data/raw/Leads X Education.csv`, git-ignored). Predicts `Converted` (0/1).

## Hard rules (follow strictly)
1. **Neural networks: TensorFlow / Keras `tf.keras.Sequential` only.** No functional/subclassed models, no PyTorch.
2. **Seed `42`** for Python, NumPy and TensorFlow via `src.data.set_seed()`; builders and `train.main()` call it.
3. **Saved model artifacts must be <= 50 MB** (check with `src.models.assert_under_size_limit`). Current ones are < 1 MB.
4. **Never invent dataset counts, metrics, timings or citations.** Read numbers from the CSV or `artifacts/results.json`,
   or compute them live. Unverified values go in docs as `TODO`, not as guesses.
5. Select models on the **validation** split only; the test split is touched only by `src/evaluate.py`.

## Commands (always use the project venv — system Python has no TensorFlow)
```bash
.venv/bin/python -m src.data        # dataset summary
.venv/bin/python -m src.train       # trains ann/cnn/bilstm -> artifacts/ (about 35 s CPU)
.venv/bin/python -m src.evaluate    # test metrics, latency, curves, failure_cases.csv
.venv/bin/python -m src.predict --json '{"Lead Origin": "API"}'
.venv/bin/streamlit run app.py      # demo GUI
.venv/bin/python -m pytest -q       # 49 unit tests (~5 s); predict tests need artifacts/ (run train + evaluate first)
```
Notebook: `notebooks/LeaderRegID_CCP_AI335.ipynb` (kernel "Python 3 (.venv)"; `RETRAIN=False` reads artifacts).
Run `train` before `evaluate`; `evaluate` adds an `evaluation` block to `results.json` (re-running `train` overwrites it).

## Layout
- `src/data.py` load/summarise/split/preprocess/serialise · `src/models.py` three Sequential builders ·
  `src/train.py` · `src/evaluate.py` · `src/predict.py` (`LeadScorer`) · `app.py` Streamlit UI · `docs/` write-ups
- `tests/`: pytest suite for data / models / predict (regression tests for the null and int-column bugs below)
- `artifacts/`: `models/{ann,cnn,bilstm}.keras`, `best_model.keras`, `preprocessor.joblib`, `results.json`,
  `learning_curves.png`, `failure_cases.csv`, `eval_predictions.csv`, `reference_profile.json` (last two written by `evaluate`)

## Gotchas learned the hard way
- **Leakage columns dropped by default:** `Tags`, `Lead Quality`, `Lead Profile`, `Last Notable Activity`
  (`data.LEAKAGE_COLS`). Judgment from the data dictionary; a with/without ablation is still a TODO.
  Sparse (>70% missing) and near-constant columns are also dropped, computed on the train split only.
- **Text models take string tensors:** wrap inputs with `models.to_text_input()` (Keras rejects NumPy `<U` arrays).
- **Text/serving skew:** `Total Time Spent on Website` is an int in training text (`1283`); a float (`1283.0`) becomes a
  different token. `predict.py` handles this via `INT_COLS`. If you change `data.lead_to_text`, retrain.
- **Missing values:** `None`/JSON `null` must become NaN (done in `LeadScorer._prepare`); `"Select"` is treated as missing.
- `evaluate` also does ROI sweep, calibration (temperature fitted on val, scored on test), drift (test vs train) and footprint; the app's
  ROI/reliability/drift views read `eval_predictions.csv` / `reference_profile.json` and show `N/A` if absent. ROI cost/value are user inputs.
- Playbook text and tier bands are fixed rules over the lead's fields (`predict.outreach_playbook`, `predict.tier_of`), not validated.
- The vectorizer lives inside the saved text models; the ANN needs `artifacts/preprocessor.joblib`.
- Scores are class-weighted model probabilities, not calibrated conversion rates.
- App routing bands (High / Nurture / Low) are a display rule, not validated.

## Style
Small, documented functions; type hints; no hard-coded dataset numbers in code. Keep results reproducible from `artifacts/`.
Commit messages end with the attribution line configured for this repo.
