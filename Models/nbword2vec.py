import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
import os
import sys

def naiveBayesW2V ():
    # Add project root so Python can import the Data package reliably
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from Data.dataprocessing import load_and_clean_data
    from Data.crossvalidation import createFolds  # import the fold function


    csv_path = os.path.join("Data", "spam.csv")
    df = load_and_clean_data(csv_path)
    print("Data loaded and cleaned!")

    texts = df["message"].astype(str).tolist()
    labels = df["label"].map({"ham": 0, "spam": 1}).values
    tokenized = [msg.split() for msg in texts]

    #make folds
    folds = createFolds(labels)

    #
    def sentence_vector(tokens, model, vector_size):
        vec = np.zeros(vector_size)
        count = 0
        for word in tokens:
            if word in model.wv:
                vec += model.wv[word]
                count += 1
        return vec / count if count > 0 else vec


    accuracies = []


    #train and test naive bayes with w2v on eac fold
    for i, (train_idx, test_idx) in enumerate(folds): #train and test the lists along the folds
        print(f"\n--- Fold {i+1} ---")

        # make train and test data
        xTrainTokens = [tokenized[j] for j in train_idx]
        xTestTokens = [tokenized[j] for j in test_idx]
        yTrain, yTest = labels[train_idx], labels[test_idx]

        #allow word2vec to train on the data
        w2v = Word2Vec(sentences=xTrainTokens, vector_size = 100, window=5, min_count=1, workers=4, sg=1)

        #make messages feature vectors
        xTrain = np.array([sentence_vector(t, w2v, 100) for t in xTrainTokens])
        xTest = np.array([sentence_vector(t, w2v, 100) for t in xTestTokens])

        #make and train model
        naiveBayes = GaussianNB()
        naiveBayes.fit(xTrain, yTrain)

        #test model and check accuracy
        yPredictions = naiveBayes.predict(xTest)
        acc = accuracy_score(yTest, yPredictions)
        accuracies.append(acc)

        print(f"Accuracy Fold {i+1}: {acc:.4f}")
        print(classification_report(yTest, yPredictions))

    #naive bayes wordtovec output
    print("\n=== Cross-Validation Summary ===")
    print("Fold Accuracies:", accuracies)
    print("Mean CV Accuracy:", np.mean(accuracies))

if __name__ == "__main__":
    naiveBayesW2V()