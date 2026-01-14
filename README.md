# House Price Prediction Web App

## Project Overview

This repository contains a small machine-learning pipeline and a Flask web app for predicting house/car prices using a dataset (included). The `ml/` folder holds data processing and model training scripts; `app.py` serves a simple web UI using templates in `templates/`.

## Repository Structure

- `app.py` - Flask web application to serve the prediction UI.
- `train.csv`, `test.csv`, `cardekho_dataset.csv` - datasets used for training and testing.
- `ml/` - ML pipeline scripts:
  - `step1_load.py` - load data
  - `step2_features_target.py` - prepare features and target
  - `step3_train_model.py` - train model
  - `step4_predict_terminal.py` - ad-hoc terminal predictor
  - `step5_evaluate_with_test_data.py` - evaluate model on test data
  - `step6_save_model.py` - save trained model to disk
  - `step7_load_and_predict.py` - load saved model and predict
- `templates/` - HTML templates (`index.html`, `result.html`) used by the Flask app

## Requirements

- Python 3.8+
- Recommended packages: `pandas`, `numpy`, `scikit-learn`, `flask`, `joblib` (or `pickle`)

You can install typical dependencies with:

```bash
pip install pandas numpy scikit-learn flask joblib
```

If you prefer to use a `requirements.txt`, create one and install with `pip install -r requirements.txt`.

## Quickstart

1. Prepare data / run preprocessing steps (examples):

```bash
python ml/step1_load.py
python ml/step2_features_target.py
```

2. Train the model:

```bash
python ml/step3_train_model.py
```

3. (Optional) Save the trained model:

```bash
python ml/step6_save_model.py
```

4. Evaluate on test data:

```bash
python ml/step5_evaluate_with_test_data.py
```

5. Run the web app (serves UI at http://127.0.0.1:5000 by default):

```bash
python app.py
```

Open your browser to the address the Flask server prints (usually `http://127.0.0.1:5000`) and use the form to submit features and get predictions.

## Running Predictions from Terminal

Use the provided scripts for CLI predictions:

```bash
python ml/step4_predict_terminal.py
python ml/step7_load_and_predict.py
```

## Notes

- Inspect the scripts under `ml/` to see how features are prepared and where models are saved/loaded.
- If you add or change dependencies, consider adding `requirements.txt` for reproducibility.

## Contributing

Small improvements, fixes, or clearer instructions are welcome. Open an issue or submit a PR.


