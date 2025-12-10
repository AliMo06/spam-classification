import numpy as np
from sklearn.model_selection import StratifiedKFold

def createFolds(dataset): #create cross validation for the cleaned data
    skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 67)
    folds = []

    for trainingIndex, testingIndex in skf.split(np.zeros(len(dataset)), dataset):
        folds.append((trainingIndex, testingIndex))

    return folds