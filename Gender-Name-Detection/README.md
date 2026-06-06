# Gender Name Detection Project

This repository contains a minimal pipeline to train a simple name-to-gender classifier using character n-gram features and scikit-learn.

Files of interest:
- `train.py` — trains a LogisticRegression model and saves `models/model.joblib`.
- `predict.py` — loads `models/model.joblib` and predicts genders for provided names (CLI) or a small sample.
- `accuracy.py` — evaluates the saved model on a held-out test split and prints accuracy and a classification report.
- `dataset/names_dataset.csv` — CSV with columns `Name,Gender` used for training/evaluation.

Quick start
1. Ensure dependencies are installed (from `requirements.txt`).
2. Run training:

```bash
C:/Users/dell/AppData/Local/Microsoft/WindowsApps/python3.12.exe train.py
```

3. Run prediction (example):

```bash
C:/Users/dell/AppData/Local/Microsoft/WindowsApps/python3.12.exe predict.py Alice Bob
```

4. Evaluate accuracy:

```bash
C:/Users/dell/AppData/Local/Microsoft/WindowsApps/python3.12.exe accuracy.py
```

Open the output page manually:

- Open `index.html` in your browser.
- Or start the local web server and browse to `http://localhost:8000`:

```bash
python serve.py
```


```bash
C:/Users/dell/AppData/Local/Microsoft/WindowsApps/python3.12.exe accuracy.py
```

Results (captured):

-- Training output:

```
Model trained and saved to models/model.joblib
Test accuracy: 0.5000
```

-- Sample predictions (default sample run):

```
Aarav -> Male
Vivaan -> Male
Aditya -> Male
Arjun -> Male
Sai -> Male
Rahul -> Male
Rohan -> Male
Karthik -> Male
Nikhil -> Male
Varun -> Male
```

-- Evaluation output:

```
Accuracy: 0.5
Classification report:
							precision    recall  f1-score   support

			Female       0.50      0.50      0.50         6
				Male       0.50      0.50      0.50         6

		accuracy                           0.50        12
	 macro avg       0.50      0.50      0.50        12
weighted avg       0.50      0.50      0.50        12
```

Notes and next steps:
- The dataset is small and imbalanced; consider expanding and cleaning labels.
- Feature improvements: name prefixes/suffixes, larger n-grams, phonetic encodings.
- Try stronger classifiers (RandomForest, XGBoost) and hyperparameter tuning.
