#Gender Name Detection

Predicts a person's gender from their first name. The model is trained on character n-grams with scikit-learn, and a small web page lets you type a name and see the prediction.

Note: This is a learning project. Names don't reliably show gender, and the dataset has only 30 names, so treat the predictions as a demo, not as fact.

How it works
Features: Each name is split into character 2-grams and 3-grams within word boundaries, using CountVectorizer(analyzer="char_wb", ngram_range=(2, 3)). For example, "Emma" becomes  e, em, mm, ma, a ,  em, emm and so on. This picks up patterns such as names ending in -a.
Model: A DecisionTreeClassifier (random_state=42) is trained on these features.
Saved artifact: The trained model, vectorizer and label encoder are saved together in models/model.joblib.
Web app: serve.py serves index.html and a /predict endpoint. It first checks whether the name is in the dataset (case-insensitive). If it is, it returns the dataset's label; if not, it falls back to the model.

Project structure
Gender-Name-Detection/
├── dataset/
│   └── names_dataset.csv   # 30 names with columns Name,Gender (15 Female, 15 Male)
├── models/
│   └── model.joblib        # Trained model + vectorizer + label encoder
├── Output/                 # Screenshots of the app and script output
├── train.py                # Trains the model and saves models/model.joblib
├── predict.py              # Predicts gender for names given on the command line
├── accuracy.py             # Prints accuracy and a classification report
├── serve.py                # Local web server (http://localhost:8000)
├── index.html              # Web page for entering a name
└── requirements.txt        # numpy, pandas, scikit-learn, joblib

Setup
Requires Python 3.8 or later.

bash
git clone https://github.com/LalitanjaliPothuri/Gender-Name-Detection.git
cd Gender-Name-Detection/Gender-Name-Detection
pip install -r requirements.txt

Run all of the commands below from inside the inner Gender-Name-Detection folder, because the scripts use relative paths such as dataset/ and models/.

Usage
1. Train the model
bash
python train.py

This saves models/model.joblib, prints the training accuracy, and shows predictions for a few sample names (Alice, Bob, Emma, John, Olivia, David). A trained model is already in the repo, so you only need this step if you change the dataset.

2. Predict from the command line
bash
python predict.py Priya Ravi Emma

The output has one line per name, in the form Name -> Gender. With no names given, it predicts the first 10 names in the dataset.

3. Check accuracy
bash
python accuracy.py

This prints the accuracy and a precision/recall/F1 report for each gender.

4. Run the web app
bash
python serve.py

Then open http://localhost:8000, type a name and click Get Gender.

Opening index.html directly from the folder won't work. The page needs serve.py running to answer /predict requests.

You can also call the API directly:

bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"name": "Priya"}'
