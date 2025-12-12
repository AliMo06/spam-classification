import os
import sys
import time
import numpy as np

from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, matthews_corrcoef
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier

def neuralOne ():
    #make project root importable
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from Data.dataprocessing import load_and_clean_data
    from Data.crossvalidation import createFolds

    csv_path = os.path.join("Data", "spam.csv")
    df = load_and_clean_data(csv_path)
    print("Data loaded and cleaned")

    #use cleaned text and encode labels
    texts = df["cleaned"].astype(str).tolist()
    labels = df["label"].map({"ham": 0, "spam": 1}).values

    #create stratified 5-fold CV based on labels
    folds = createFolds(labels)
    print(f"{len(folds)} folds created for cross-validation.")

    #vectorize all texts once with tf-idf
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)   # unigrams + bigrams
    )
    X = vectorizer.fit_transform(texts).toarray()
    y = labels

    def build_model(random_state: int = 42) -> MLPClassifier:

        model = MLPClassifier(
            hidden_layer_sizes=(64,),  # one hidden layer with 64 units
            activation="relu",
            solver="adam",
            max_iter=50,               # increase if convergence warnings appear
            random_state=random_state,
        )
        return model

    #cross validation and evaluation
    fold_accuracies = []
    fold_train_times = []
    fold_predict_times = []

    all_y_true = []
    all_y_pred = []

    for fold_idx, (train_idx, test_idx) in enumerate(folds, start=1):
        print(f"\n--- Fold {fold_idx} ---")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = build_model(random_state=fold_idx)

        #train
        start_train = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_train

        #predict
        start_pred = time.time()
        y_scores = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        predict_time = time.time() - start_pred

        acc = accuracy_score(y_test, y_pred)

        print(f"Fold {fold_idx} accuracy: {acc:.4f}")
        print(f"Fold {fold_idx} training time: {train_time:.3f} s")
        print(f"Fold {fold_idx} prediction time: {predict_time:.5f} s")

        fold_accuracies.append(acc)
        fold_train_times.append(train_time)
        fold_predict_times.append(predict_time)

        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

    avg_accuracy = np.mean(fold_accuracies)
    avg_train_time = np.mean(fold_train_times)
    avg_predict_time = np.mean(fold_predict_times)

    cm = confusion_matrix(all_y_true, all_y_pred)
    cm = confusion_matrix(all_y_true, all_y_pred)
    precision = precision_score(all_y_true, all_y_pred)
    recall = recall_score(all_y_true, all_y_pred)
    f1 = f1_score(all_y_true, all_y_pred)
    mcc = matthews_corrcoef(all_y_true, all_y_pred)

    print("\n=== CROSS-VALIDATION SUMMARY ===")
    for i, acc in enumerate(fold_accuracies, start=1):
        print(f"Fold {i} accuracy: {acc:.4f}")
    print(f"Mean Accuracy: {avg_accuracy:.4f}")
    print(f"Average Training Time per Fold: {avg_train_time:.3f} s")
    print(f"Average Prediction Time per Fold: {avg_predict_time:.5f} s")
    print("\nConfusion Matrix (all folds):")
    print(cm)
    print("\n==================== METRICS SUMMARY ====================")
    print(f"Accuracy: {avg_accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"MCC: {mcc:.4f}")
    print("=========================================================")




if __name__ == "__main__":
    neuralOne()