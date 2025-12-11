#Program will be ran here, models will be coded in thier respective files
from Models.bert import bert
from Models.decisiontree import decisionTree
from Models.naivebayes import naiveBayes
from Models.nbword2vec import naiveBayesW2V
from Models.neural1layer import neuralOne
from Models.neural5layer import neuralFive

import matplotlib


if __name__ == "__main__":
    print("=========RUNNING BERT=========\n")
    bert()
    print("\n=========RUNNING Desicion Tree=========\n")
    decisionTree()
    print("\n=========RUNNING Naive Bayes=========\n")
    naiveBayes()
    print("\n=========RUNNING Naive Bayes (Gaussian, Word2Vec)=========\n")
    naiveBayesW2V()
    print("\n=========RUNNING 1 Layer Neural Network=========\n")
    neuralOne()
    print("\n=========RUNNING 5 Layer Neural Network=========\n")
    neuralFive()
