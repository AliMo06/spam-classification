#Program will be ran here, models will be coded in thier respective files
from Models.bert import bert
from Models.decisiontree import decisionTree
from Models.naivebayes import naiveBayes
from Models.nbword2vec import naiveBayesW2V
from Models.neural1layer import neuralOne
from Models.neural5layer import neuralFive
import time 
import matplotlib


if __name__ == "__main__":

    print("=========RUNNING BERT=========\n")
    start = time.perf_counter()
    bert()
    totalTime = time.perf_counter() - start
    print(f"{totalTime:.6f} seconds")

    print("\n=========RUNNING Desicion Tree=========\n")
    start = time.perf_counter()
    decisionTree()
    totalTime = time.perf_counter() - start
    print(f"{totalTime:.6f} seconds")

    print("\n=========RUNNING Naive Bayes=========\n")
    start = time.perf_counter()
    naiveBayes()
    totalTime = time.perf_counter() - start
    print(f"{totalTime:.6f} seconds")
    
    print("\n=========RUNNING Naive Bayes (Gaussian, Word2Vec)=========\n")
    start = time.perf_counter()
    naiveBayesW2V()
    totalTime = time.perf_counter() - start
    print(f"{totalTime:.6f} seconds")

    print("\n=========RUNNING 1 Layer Neural Network=========\n")
    start = time.perf_counter()
    neuralOne()
    totalTime = time.perf_counter() - start
    print(f"{totalTime:.6f} seconds")

    print("\n=========RUNNING 5 Layer Neural Network=========\n")
    start = time.perf_counter()
    neuralFive()
    totalTime = time.perf_counter() - start
    print(f"{totalTime:.6f} seconds")
