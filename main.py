import sys
from Models.bert import bert
from Models.decisiontree import decisionTree
from Models.naivebayes import naiveBayes
from Models.nbword2vec import naiveBayesW2V
from Models.neural1layer import neuralOne
from Models.neural5layer import neuralFive
import time

if __name__ == "__main__":
    # List of models to run; default is all
    models_to_run = sys.argv[1:] if len(sys.argv) > 1 else ["bert", "dt", "nb", "nbw2v", "nn1", "nn5"]

    if "bert" in models_to_run:
        print("=========RUNNING BERT=========\n")
        start = time.perf_counter()
        bert()
        totalTime = time.perf_counter() - start
        print(f"{totalTime:.6f} seconds")

    if "dt" in models_to_run:
        print("\n=========RUNNING Decision Tree=========\n")
        start = time.perf_counter()
        decisionTree()
        totalTime = time.perf_counter() - start
        print(f"{totalTime:.6f} seconds")

    if "nb" in models_to_run:
        print("\n=========RUNNING Naive Bayes=========\n")
        start = time.perf_counter()
        naiveBayes()
        totalTime = time.perf_counter() - start
        print(f"{totalTime:.6f} seconds")

    if "nbw2v" in models_to_run:
        print("\n=========RUNNING Naive Bayes (Word2Vec)=========\n")
        start = time.perf_counter()
        naiveBayesW2V()
        totalTime = time.perf_counter() - start
        print(f"{totalTime:.6f} seconds")

    if "nn1" in models_to_run:
        print("\n=========RUNNING 1 Layer Neural Network=========\n")
        start = time.perf_counter()
        neuralOne()
        totalTime = time.perf_counter() - start
        print(f"{totalTime:.6f} seconds")

    if "nn5" in models_to_run:
        print("\n=========RUNNING 5 Layer Neural Network=========\n")
        start = time.perf_counter()
        neuralFive()
        totalTime = time.perf_counter() - start
        print(f"{totalTime:.6f} seconds")
