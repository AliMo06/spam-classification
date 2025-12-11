import os
import sys
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef
)

def neuralFive ():
    # Add project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Load cleaned data
    from Data.dataprocessing import load_and_clean_data
    from Data.crossvalidation import createFolds

    csv_path = os.path.join("Data", "spam.csv")
    df = load_and_clean_data(csv_path)

    texts = df["cleaned"].astype(str)
    labels = df["label"].map({"ham": 0, "spam": 1}).astype(np.float32)

    # TF-IDF features
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(texts).toarray()
    y = np.array(labels)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Build 5-layer neural network
    model = Sequential([
        Dense(512, activation="relu", input_shape=(X_train.shape[1],)),
        Dropout(0.2),

        Dense(256, activation="relu"),
        Dropout(0.2),

        Dense(128, activation="relu"),
        Dropout(0.2),

        Dense(64, activation="relu"),
        Dropout(0.1),

        Dense(1, activation="sigmoid")
    ])

    model.compile(optimizer=Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])

    # Train
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=5,
        batch_size=32,
        verbose=1
    )

    #cross validation
    accuracies = []
    trainTimes = []
    predictTimes = []

    # Predictions
    y_pred_probs = model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    print("\nModel Results")
    print("Accuracy:", acc)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("MCC:", mcc)

    # Save model + vectorizer
    save_dir = os.path.dirname(os.path.abspath(__file__))

    model.save(os.path.join(save_dir, "five_layer_nn.h5"))
    joblib.dump(vectorizer, os.path.join(save_dir, "tfidf_vectorizer.joblib"))

    print("\nModel saved!")

if __name__ == "__main__":
    neuralFive()
