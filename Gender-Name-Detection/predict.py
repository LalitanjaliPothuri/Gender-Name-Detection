import sys
import joblib
import pandas as pd


def main():
	data = joblib.load("models/model.joblib")
	clf = data['model']
	vec = data['vectorizer']
	le = data['label_encoder']

	if len(sys.argv) > 1:
		names = sys.argv[1:]
	else:
		df = pd.read_csv("dataset/names_dataset.csv")
		names = df['Name'].astype(str).head(10).tolist()

	X = vec.transform(names)
	preds = clf.predict(X)
	labels = le.inverse_transform(preds)

	for name, label in zip(names, labels):
		print(f"{name} -> {label}")


if __name__ == '__main__':
	main()