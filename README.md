# Network intrusion detection on UNSW-NB15

**Question:** Can we tell normal network flows from attacks, and identify the attack category, using flow-level features from UNSW-NB15?

## Data

- Kaggle dataset `mrwellsdavid/unsw-nb15` (curated training and testing CSVs). See [data/README.md](data/README.md) for provenance.
- The two curated files are combined (257,673 flows) and re-split with a stratified 80/20 split on `attack_cat`, avoiding the known train/test distribution shift.
- Identifier `id`, `label`, and `attack_cat` are excluded from the features.

## Method

- **Baseline:** logistic regression (scaled numeric features, one-hot categorical features).
- **Main model:** LightGBM (400 trees, 63 leaves, learning rate 0.05).
  - Binary model: attack vs normal, threshold 0.5.
  - Multiclass model: 10 classes (Normal plus 9 attack categories), with square-root balanced class weights. Full balancing reduced macro-F1 on the rare classes in my test, so I used the milder weighting.
- **Metrics:** macro-F1, PR-AUC, ROC-AUC, and per-class recall on the held-out 20% test split (51,535 flows).

## Results

| Model | Binary macro-F1 | Binary PR-AUC | Binary ROC-AUC | Category macro-F1 |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.898 | 0.985 | 0.976 | n/a |
| LightGBM (main) | **0.945** | **0.996** | **0.992** | **0.613** |

Per-class recall (LightGBM, category model): Normal 0.94, Generic 0.98, Reconnaissance 0.79, Shellcode 0.77, DoS 0.69, Fuzzers 0.61, Exploits 0.62, Worms 0.49, Backdoor 0.16, Analysis 0.12.

Rare classes (Analysis, Backdoor, Worms) are the weak spot. Most of the errors are confusions between DoS, Exploits, and Analysis.

### Key charts

![Attack category confusion matrix](reports/figures/confusion_matrix.png)

![Precision-recall curve](reports/figures/precision_recall_curve.png)

![Feature importance](reports/figures/feature_importance.png)

Other figures (class balance, attack category counts) are in `reports/figures/`.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
# download the dataset into data/raw (see data/README.md)
.venv/bin/python -m ids_unsw.train          # writes models/model.joblib
jupytext --to ipynb notebooks/intrusion_detection.py
jupyter nbconvert --to notebook --execute --inplace notebooks/intrusion_detection.ipynb
.venv/bin/python -m pytest
```

## API

Start the service (it loads `models/model.joblib` at startup and fails with a clear error if the file is missing):

```bash
.venv/bin/uvicorn ids_unsw.api:create_app --factory --port 8000
```

- `GET /health` returns `{"status": "ok"}`.
- `POST /predict` takes the 42 flow features as JSON and returns `attack`, `attack_category`, and `probability_attack`. Malformed requests get HTTP 422.

Example request. `record.json` is a JSON object with all 42 flow fields named as in `FlowRecord` in `src/ids_unsw/api.py`, for example one row of the test CSV (`UNSW_NB15_testing-set.csv`) without `id`, `label`, or `attack_cat`:

```bash
curl -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d @record.json
# {"attack":true,"attack_category":"DoS","probability_attack":0.9986}
```

That response came from a real test-set flow whose true label is Backdoor. The model predicted a DoS-type attack, which illustrates the category confusion discussed above.

## Limitations

- **Lab benchmark:** UNSW-NB15 is a synthetic benchmark generated in a lab environment. These results do not show generalisation to production traffic, different network topologies, or new attack tools.
- **Rare classes:** Analysis, Backdoor, and Worms have few examples and low recall. Category predictions should not be trusted without review.
- **Feature availability:** the features are flow statistics computed by the dataset's tooling. A production sensor would need to reproduce them exactly.
- **License unverified:** the Kaggle API returned no license for the dataset. Verify the terms on the Kaggle page before any reuse.
