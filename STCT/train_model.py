import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
df = pd.read_csv("support_tickets.csv")

# Features and labels
X = df["Ticket"]
y = df["Category"]

# Convert text to numerical features
vectorizer = TfidfVectorizer(stop_words="english")
X_vector = vectorizer.fit_transform(X)

# Train classifier
model = MultinomialNB()
model.fit(X_vector, y)

# Save model and vectorizer
joblib.dump(model, "ticket_classifier.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model saved successfully!")