import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import joblib


def main():
	df = pd.read_csv("dataset/names_dataset.csv")
	X = df['Name'].astype(str)
	y = df['Gender'].astype(str)

	vec = CountVectorizer(analyzer='char_wb', ngram_range=(2, 3))
	X_vec = vec.fit_transform(X)

	le = LabelEncoder()
	y_enc = le.fit_transform(y)

	clf = DecisionTreeClassifier(random_state=42)
	clf.fit(X_vec, y_enc)

	os.makedirs("models", exist_ok=True)
	joblib.dump({'model': clf, 'vectorizer': vec, 'label_encoder': le}, "models/model.joblib")

	train_accuracy = clf.score(X_vec, y_enc)
	print("Model trained and saved to models/model.joblib")
	print(f"Training accuracy: {train_accuracy:.4f}")

	sample_names = ["Alice", "Bob", "Emma", "John", "Olivia", "David"]
	sample_vec = vec.transform(sample_names)
	sample_preds = clf.predict(sample_vec)
	sample_labels = le.inverse_transform(sample_preds)

	print("\nSample predictions:")
	for name, label in zip(sample_names, sample_labels):
		print(f"{name} -> {label}")


if __name__ == '__main__':
	main()