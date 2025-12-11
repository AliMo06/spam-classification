import os
import sys
import time
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef)

def naiveBayes():
    # Get data
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from Data.dataprocessing import load_and_clean_data

    path = os.path.join("Data", "spam.csv")
    data = load_and_clean_data(path)

    # Extract data
    X = data["cleaned"]
    labels = data["label"]

    # Split data
    x_train, x_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

    vectorizer = CountVectorizer()
    X_train_vectors = vectorizer.fit_transform(x_train)
    X_test_vectors = vectorizer.transform(x_test)

    model = MultinomialNB()
    start_train = time.time()
    model.fit (X_train_vectors, y_train)
    training_time = time.time() - start_train

    start_test = time.time()
    y_pred = model.predict(X_test_vectors)
    classification_time = time.time() - start_test

    test_accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label="spam")
    recall = recall_score(y_test, y_pred, pos_label="spam")
    f1 = f1_score(y_test, y_pred, pos_label="spam")
    mcc = matthews_corrcoef(y_test, y_pred)

    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"Training Time: {training_time:.6f} seconds")
    print(f"Classification Time: {classification_time:.6f} seconds")
