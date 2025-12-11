#Program will be ran here, models will be coded in thier respective files
from Models.bert import bert
from Models.decisiontree import decisionTree
from Models.naivebayes import naiveBayes
from Models.nbword2vec import naiveBayesW2V
from Models.neural1layer import neuralOne
from Models.neural5layer import neuralFive

if __name__ == "__main__":
    bert()
    decisionTree()
    naiveBayes()
    naiveBayesW2V()
    neuralOne()
    neuralFive()
