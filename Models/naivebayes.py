import os
import sys
import time
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    classification_report)

def naiveBayes():
    # Get data
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from Data.dataprocessing import load_and_clean_data
    from Data.crossvalidation import createFolds

    path = os.path.join("Data", "spam.csv")
    data = load_and_clean_data(path)

    # Extract data
    X = data["cleaned"]
    y = data["label"]

    folds = createFolds(y)

    # stats for each fold
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    mccs = []
    training_times = []
    classification_times = []

    for i, (train_idx, test_idx) in enumerate(folds):
        print(f"\n--- Fold {i+1} ---")

        # Prepare train and test data
        xTrain = [X[j] for j in train_idx]
        xTest = [X[j] for j in test_idx]
        yTrain = [y[j] for j in train_idx]
        yTest = [y[j] for j in test_idx]

        # vectorize data
        vectorizer = CountVectorizer()
        xTrainVectors = vectorizer.fit_transform(xTrain)
        xTestVectors = vectorizer.transform(xTest)

        #train
        model = MultinomialNB()
        start_train = time.perf_counter()
        model.fit(xTrainVectors, yTrain)
        training_time = time.perf_counter() - start_train
        training_times.append(training_time)

        #test
        start_test = time.perf_counter()
        yPrediction = model.predict(xTestVectors)
        classification_time = time.perf_counter() - start_test
        classification_times.append(classification_time)

        #calculate metrics
        acc = accuracy_score(yTest, yPrediction)
        prec = precision_score(yTest, yPrediction, pos_label="spam")
        rec = recall_score(yTest, yPrediction, pos_label="spam")
        f1 = f1_score(yTest, yPrediction, pos_label="spam")
        mcc = matthews_corrcoef(yTest, yPrediction)

        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)
        mccs.append(mcc)

        # Output fold results
        print(f"Accuracy Fold {i+1}: {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"MCC: {mcc:.4f}")
        print(f"Training Time: {training_time:.6f} seconds")
        print(f"Classification Time: {classification_time:.6f} seconds")
        print("Classification Report:")
        print(classification_report(yTest, yPrediction))

    # Print mean cross-validation results
    print("\n" + "="*50)
    print("CROSS-VALIDATION SUMMARY")
    print("="*50)
    print(f"Mean Accuracy: {np.mean(accuracies):.4f} (+/- {np.std(accuracies):.4f})")
    print(f"Mean Precision: {np.mean(precisions):.4f} (+/- {np.std(precisions):.4f})")
    print(f"Mean Recall: {np.mean(recalls):.4f} (+/- {np.std(recalls):.4f})")
    print(f"Mean F1 Score: {np.mean(f1_scores):.4f} (+/- {np.std(f1_scores):.4f})")
    print(f"Mean MCC: {np.mean(mccs):.4f} (+/- {np.std(mccs):.4f})")
    print(f"Mean Training Time: {np.mean(training_times):.6f} seconds")
    print(f"Mean Classification Time: {np.mean(classification_times):.6f} seconds")


if __name__ == "__main__":
    naiveBayes()