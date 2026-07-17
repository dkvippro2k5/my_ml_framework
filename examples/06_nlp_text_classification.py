"""
examples/06_nlp_text_classification.py
=========================================
End-to-end NLP text classification pipeline: raw text -> CountVectorizer
-> TF-IDF weighting -> MultinomialNB, classifying short movie-review-style
snippets as positive or negative sentiment.

Run: python examples/06_nlp_text_classification.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from data.text_extraction import CountVectorizer, TfidfTransformer
from models.naive_bayes.multinomial_nb import MultinomialNB

POSITIVE_DOCS = [
    "this movie was absolutely fantastic and brilliant",
    "I loved the acting and the story was amazing",
    "a wonderful and heartwarming film with great performances",
    "incredible cinematography and a beautiful soundtrack",
    "one of the best movies I have ever seen truly great",
]

NEGATIVE_DOCS = [
    "this movie was terrible and boring",
    "I hated the acting and the story was awful",
    "a dull and disappointing film with poor performances",
    "bad cinematography and an annoying soundtrack",
    "one of the worst movies I have ever seen truly awful",
]


def main():
    documents = POSITIVE_DOCS + NEGATIVE_DOCS
    labels = np.array([1] * len(POSITIVE_DOCS) + [0] * len(NEGATIVE_DOCS))

    vectorizer = CountVectorizer()
    counts = vectorizer.fit_transform(documents)

    tfidf = TfidfTransformer()
    features = tfidf.fit_transform(counts)

    model = MultinomialNB(alpha=1.0)
    model.fit(features, labels)

    train_acc = model.evaluate(features, labels)["accuracy"]
    print(f"Vocabulary size : {len(vectorizer.vocabulary_)}")
    print(f"Training accuracy: {train_acc:.4f}\n")

    new_docs = ["what a fantastic and brilliant story", "this was a boring and awful film"]
    new_counts = vectorizer.transform(new_docs)
    new_features = tfidf.transform(new_counts)
    preds = model.predict(new_features)

    for doc, pred in zip(new_docs, preds):
        sentiment = "POSITIVE" if pred == 1 else "NEGATIVE"
        print(f"'{doc}' -> {sentiment}")


if __name__ == "__main__":
    main()
