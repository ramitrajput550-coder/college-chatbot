"""
Intent Classification Model Training Script
--------------------------------------------
Ye script intents.json se data read karke ek TF-IDF + Naive Bayes
classifier train karta hai jo user ke message ka intent (tag) predict karega.

Run: python train_model.py
Output: model.pkl aur vectorizer.pkl banega
"""

import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Step 1: Load intents data
with open("intents.json", "r", encoding="utf-8") as f:
    data = json.load(f)

patterns = []   # X -> user ke sawaal (training text)
tags = []       # y -> uska intent label

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern.lower())
        tags.append(intent["tag"])

print(f"Total training examples: {len(patterns)}")
print(f"Total intents: {len(set(tags))}")

# Step 2: Text ko numbers mein convert karo (TF-IDF Vectorization)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(patterns)

# Step 3: Naive Bayes classifier train karo
model = MultinomialNB()
model.fit(X, tags)

# Step 4: Model aur vectorizer save karo (taaki app.py mein reuse ho sake)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model training complete!")
print("Files saved: model.pkl, vectorizer.pkl")
