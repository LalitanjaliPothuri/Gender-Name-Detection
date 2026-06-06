import joblib
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score


def main():
	data = joblib.load("models/model.joblib")
	clf = data['model']
	vec = data['vectorizer']
	le = data['label_encoder']

	df = pd.read_csv("dataset/names_dataset.csv")
	X = df['Name'].astype(str)
	y = le.transform(df['Gender'].astype(str))

	X_vec = vec.transform(X)
	preds = clf.predict(X_vec)

	print("Accuracy on full dataset:", accuracy_score(y, preds))
	print("Classification report:")
	print(classification_report(y, preds, target_names=le.classes_))


if __name__ == '__main__':
	main()