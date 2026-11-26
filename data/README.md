# Data provenance

- **Source:** Kaggle dataset `mrwellsdavid/unsw-nb15` (UNSW-NB15, a network intrusion dataset from the UNSW Canberra Cyber Range Lab).
- **Download command:** `kaggle datasets download -d mrwellsdavid/unsw-nb15 -p data/raw --unzip`
- **Date read:** 2026-11-26
- **License:** the Kaggle API did not return a license field for this dataset. Verify on the Kaggle page before any reuse: https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15
- **Files in `data/raw/`** (not committed):
  - `UNSW_NB15_training-set.csv` (82,332 rows) and `UNSW_NB15_testing-set.csv` (175,341 rows). These are the curated splits used by this project. They are combined and re-split with a stratified split.
  - `UNSW-NB15_1.csv` to `UNSW-NB15_4.csv` (raw flow records, not used), `NUSW-NB15_features.csv` (feature dictionary), `UNSW-NB15_LIST_EVENTS.csv` (not used).
