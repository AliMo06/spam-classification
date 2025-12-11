import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import torch
from transformers import AutoTokenizer, AutoModel
import os
import sys

def bert():
    # Add project root so Python can import the Data package reliably
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from Data.dataprocessing import load_and_clean_data
    from Data.crossvalidation import createFolds  # import the fold function

    # load the cleaned data

    csv_path = os.path.join("Data", "spam.csv")
    df = load_and_clean_data(csv_path)
    print("Data loaded and cleaned!")

    texts = df["message"].astype(str).tolist()
    labels = df["label"].map({"ham": 0, "spam": 1}).values

    #get fold indices
    folds = createFolds(labels)

    #can we use gpu, if not then we will have to settle for cpu training times
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 

    #use tinyBERT for the feature vector extraction
    tokenizer = AutoTokenizer.from_pretrained("huawei-noah/TinyBERT_General_4L_312D")
    model = AutoModel.from_pretrained("huawei-noah/TinyBERT_General_4L_312D").to(device)
    model.eval()  # set to evaluation mode

    #function for BERT to turn texts to feature vectors
    def encodeMessages(messages, batchSize=32): #run in batches of 32 
        featureVectors = []
        for i in range(0, len(messages), batchSize):
            #tokenization
            batch = messages[i:i+batchSize] #divdes the data into 32 messages a piece
            #some message length parameters, and returning data as pytorch tensors
            encoded = tokenizer(batch, padding = True, truncation = True, max_length = 128, return_tensors = "pt") 
            encoded = {k:v.to(device) for k,v in encoded.items()} #move to device

            with torch.no_grad(): # no need for gradient since we arent training
                outputs = model(**encoded) #produces the vectors
                featureVectorsTemp = outputs.last_hidden_state[:,0,:].cpu().numpy() #pull all feature vectors
                featureVectors.append(featureVectorsTemp) #store feature vectors in a list

        return np.vstack(featureVectors)

    #accurcy list for cross validation
    accuracies = []

    #cross validation loop
    for i, (trainIndex, testIndex) in enumerate(folds):
        print(f"\n--- Fold {i+1} ---")

        #train/test split
        xTrainTexts = [texts[j] for j in trainIndex]
        xTestTexts = [texts[j] for j in testIndex]
        yTrain, yTest = labels[trainIndex], labels[testIndex]

        #let bert do what bert does best
        xTrain = encodeMessages(xTrainTexts)
        xTest = encodeMessages(xTestTexts)

        #train logistic regression with bert vectors
        clf = LogisticRegression(max_iter=500)
        clf.fit(xTrain, yTrain)

        #test model and check accuracy
        yPredictions = clf.predict(xTest)
        acc = accuracy_score(yTest, yPredictions)
        accuracies.append(acc)

        print(f"Accuracy Fold {i+1}: {acc:.4f}") #accuracy to 4 decimals
        print(classification_report(yTest, yPredictions))

    #output for BERT
    print("\n=== Cross-Validation Summary ===")
    print("Fold Accuracies:", accuracies)
    print("Mean CV Accuracy:", np.mean(accuracies))

if __name__ == "__main__":
    bert()