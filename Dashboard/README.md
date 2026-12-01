# Smart Parking Prediction Dashboard — Multi-Model Edition (v3)

**Project:** AI for IT Professionals · Assessment 2 · Parking Birmingham 2016 (UCI)

This ZIP contains a **real three-model parking prediction dashboard**. The model selector changes actual historical forecasts **and** new manual what-if predictions across:

- **Random Forest** (the model selected using chronological validation MAE)
- **Gradient Boosting** (HistGradientBoostingRegressor)
- **Linear Regression**

The Historical Baseline is also compared in all summary tables but does not require a fitted pipeline.

## Requirements and macOS setup

Use **Python 3.12** (the independently managed `uv` distribution works around macOS Homebrew `pyexpat` conflicts). The supplied model files were fitted using **scikit-learn 1.8.0**. Do not load them with the earlier v2 dashboard's scikit-learn 1.6.1 environment unless you upgrade it.

From Terminal, inside the extracted project directory:

```bash
brew install uv                       # Skip if already installed
uv python install 3.12               # Skip if already installed
uv venv --python 3.12 --managed-python .venv-parking-v3
source .venv-parking-v3/bin/activate
uv pip install -r requirements.txt
python -m streamlit run app.py --server.fileWatcherType none
```

If you prefer to use the existing activated virtual environment instead, ensure its `scikit-learn` version is **1.8.0**, and reinstall from **this ZIP's** `requirements.txt`.

Open the address printed by Streamlit (usually http://localhost:8501).

## Dashboard controls

1. **Machine learning model** — choose one of three fitted pipelines.
2. **Historical replay** — choose car park and held-out observation; all displayed predictions and charts follow the chosen algorithm. No saved-model loading required for this mode.
3. **What-if prediction** — choose a training-seen car park, a historical example time, and **current occupied spaces**. The chosen pipeline predicts occupancy approximately one hour later. This is **not a live prediction**, and a future date is not validated by the historical 2016 data.
4. **Model comparison** — regression metrics and derived binary Nearly Full status metrics; the confusion matrix is recomputed for the selected model.
5. **Model-specific SHAP** — two verified held-out explanations for the selected algorithm, with original six features and a base-plus-SHAP arithmetic check. These saved cases do **not** explain arbitrary new what-if inputs.
6. **Workflow and evidence** — landscape-oriented interactive Sankey workflow and CSV exports.

## Real data and reproducibility

Source: original Practical 1 `parking_1hour_training_examples.csv` provided in `source_data/`. Reproduced using the original Practical 2 cleaning, 70/15/15 timestamp boundaries and future-target embargo, input features and fixed hyperparameters. No synthetic rows were used.

- 30,521 valid one-hour examples
- 22,004 training; 3,900 validation; 4,564 test
- Six input variables: `SystemCodeNumber`, `Capacity`, `hour`, `day_of_week`, `month`, `Occupancy`
- Historical baseline: current occupancy used as the future occupancy prediction
- All outputs clipped to physical range `[0, capacity]` for evaluation and display
- Nearly Full defined as at least **90% predicted occupancy**; these metrics are from thresholded regression predictions, not a separately trained classifier

The `model_data/` directory includes three fitted pipelines, model-specific test predictions, four-model regression and classification tables, and two verified SHAP explanations per ML model. The results reproduce the user's earlier reported metrics to the shown precision.

### Training source

For reproducibility (and to regenerate all pipeline files), run:

```bash
uv pip install -r requirements_training.txt
python retrain_all_models.py
python make_figures.py
```

The script **overwrites** files in `model_data/` and saves a new model card. The equivalent `SmartParking_03_MultiModel_Training.ipynb` separates the methodology into six explained sections; in Colab you can upload the Practical 1 evidence ZIP when asked.

## Evidence for Assignment 2

Capture **your own** screenshots of the Streamlit app after actually running it:

1. Historical replay for Random Forest and Linear Regression (same site and observation)
2. The selected-model comparison and confusion matrix
3. What-if mode changing model with the same inputs
4. Model-specific SHAP cases (e.g., Random Forest vs Gradient Boosting)
5. Interactive workflow

Include the app version, Python/scikit-learn versions, metric CSVs, and data cleaning log in the appendix. The ZIP's code checks passed for all six dashboard paths; **a live visual test on your Mac is still needed** before claiming a deployed prototype.

## Limitations

These are UK observations from October–December 2016, not live sensors or New Zealand operational evidence. Historical/test prediction quality can differ substantially by site; one held-out parking site was not seen during fitting. New what-if forecasts require a manually entered current occupancy value. SHAP feature attribution does not establish causal relationships, fairness, or environmental savings. AI-assisted coding must be declared.

**Dashboard attribution:** Developed by ChatGPT (per requested footer).
