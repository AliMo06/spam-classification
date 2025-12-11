import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import numpy as np
import os
import sys

# Add project root so Python can import the Data package reliably
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
	sys.path.insert(0, project_root)

from Data.dataprocessing import load_and_clean_data
from Data.crossvalidation import createFolds

# load the cleaned data

csv_path = os.path.join("Data", "spam.csv")
df = load_and_clean_data(csv_path)
print("Data loaded and cleaned!")

#Feature functions 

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
# extact features 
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

#train decision tree 

from sklearn.tree import DecisionTreeClassifier

def decisionTree():
    # Extract features
    X, y = extract_features(df)
    folds = createFolds(y)  # your custom folding function


    accuracies = []

    for i, (train_idx, test_idx) in enumerate(folds):
        print(f"\n--- Fold {i+1} ---")

        # Prepare train and test data
        xTrain = [X[j] for j in train_idx]
        xTest = [X[j] for j in test_idx]
        yTrain = [y[j] for j in train_idx]
        yTest = [y[j] for j in test_idx]

        # Train Decision Tree classifier
        clf = DecisionTreeClassifier(random_state=42)
        clf.fit(xTrain, yTrain)

        # Test model
        yPrediction = clf.predict(xTest)
        acc = accuracy_score(yTest, yPrediction)
        accuracies.append(acc)

        #output
        print(f"Accuracy Fold {i+1}: {acc:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(yTest, yPrediction))
        print("Classification Report:")
        print(classification_report(yTest, yPrediction))

    print(f"\nMean Cross-Validation Accuracy: {np.mean(accuracies):.4f}")

    print("Accuracy:", accuracy_score(yTest, yPrediction))
    print("Confusion Matrix:")
    print(confusion_matrix(yTest, yPrediction))

    # Save it
    save_dir = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(save_dir, "decision_tree_model.joblib")
    joblib.dump(clf, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    decisionTree()