import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score, f1_score, matthews_corrcoef
from sklearn.tree import DecisionTreeClassifier
import joblib
import numpy as np
import os
import sys
import time

# Add project root so Python can import the Data package reliably
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from Data.dataprocessing import load_and_clean_data
from Data.crossvalidation import createFolds

# Load the cleaned data
csv_path = os.path.join("Data", "spam.csv")
df = load_and_clean_data(csv_path)
print("Data loaded and cleaned!")

# Feature functions
def message_length(msg):
    return len(msg)

def num_special_chars(msg):
    return sum(not c.isalnum() and not c.isspace() for c in msg)

def num_uppercase(msg):
    return sum(c.isupper() for c in msg)

def num_digits(msg):
    return sum(c.isdigit() for c in msg)

def contains_free(msg):
    return int("free" in msg.lower())

def contains_win(msg):
    return int("win" in msg.lower())

def num_exclamation(msg):
    return msg.count("!")

# Extract features
def extract_features(df):
    X = []
    y = []
    for i, row in df.iterrows():
        msg = row["cleaned"]
        label = row["label"]
        features = [
            message_length(msg),
            num_special_chars(msg),
            num_uppercase(msg),
            num_digits(msg),
            contains_free(msg),
            contains_win(msg),
            num_exclamation(msg)
        ]
        X.append(features)
        y.append(label)
    return X, y

# Train Decision Tree
def decisionTree():
    X, y = extract_features(df)
    folds = createFolds(y)  # your custom folding function

    for i, (train_idx, test_idx) in enumerate(folds):
        print(f"\n--- Fold {i+1} ---")

        # Prepare train and test data
        xTrain = [X[j] for j in train_idx]
        xTest = [X[j] for j in test_idx]
        yTrain = [y[j] for j in train_idx]
        yTest = [y[j] for j in test_idx]

        # Train classifier
        start_train = time.perf_counter()
        clf = DecisionTreeClassifier(random_state=42)
        clf.fit(xTrain, yTrain)
        train_time = time.perf_counter() - start_train

        # Test model
        start_class = time.perf_counter()
        yPrediction = clf.predict(xTest)
        classify_time = time.perf_counter() - start_class

        # Output fold results (existing code)
        print(f"Accuracy Fold {i+1}: {accuracy_score(yTest, yPrediction):.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(yTest, yPrediction))
        print("Classification Report:")
        print(classification_report(yTest, yPrediction))

    # ================== ADD METRICS SUMMARY ==================
    print("\n==================== METRICS SUMMARY ====================")
    acc = accuracy_score(yTest, yPrediction)
    prec = precision_score(yTest, yPrediction, pos_label="spam")
    rec = recall_score(yTest, yPrediction, pos_label="spam")
    f1 = f1_score(yTest, yPrediction, pos_label="spam")
    mcc = matthews_corrcoef(yTest, yPrediction)
    
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"Training Time (last fold): {train_time:.6f} seconds")
    print(f"Classification Time (last fold): {classify_time:.6f} seconds")
    print("==========================================================")

    # Save model (last fold)
    save_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(save_dir, "decision_tree_model.joblib")
    joblib.dump(clf, model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    decisionTree()
