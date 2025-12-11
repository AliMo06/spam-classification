#Program will be ran here, models will be coded in thier respective files
from Models.bert import bert
from Models.decisiontree import decisionTree
from Models.naivebayes import naiveBayes
from Models.nbword2vec import naiveBayesW2V
from Models.neural1layer import neuralOne
from Models.neural5layer import neuralFive

if __name__ == "__main__":
    print("=========RUNNING BERT=========")
    bert()
    print("=========RUNNING Desicion Tree=========")
    decisionTree()
    print("=========RUNNING Naive Bayes=========")
    naiveBayes()
    print("=========RUNNING Naive Bayes (Gaussian, Word2Vec)=========")
    naiveBayesW2V()
    print("=========RUNNING 1 Layer Neural Network=========")
    neuralOne()
    print("=========RUNNING 5 Layer Neural Network=========")
    neuralFive()
