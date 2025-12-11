import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    precision_score, 
    recall_score, 
    f1_score, 
    matthews_corrcoef,
    confusion_matrix
)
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

    #lists for cross validation
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    mccs = []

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

        #test model and check stats
        yPredictions = clf.predict(xTest)

        #metric calculations
        acc = accuracy_score(yTest, yPredictions)
        prec = precision_score(yTest, yPredictions, pos_label=1)
        rec = recall_score(yTest, yPredictions, pos_label=1)
        f1 = f1_score(yTest, yPredictions, pos_label=1)
        mcc = matthews_corrcoef(yTest, yPredictions)

        #keep metrics
        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)
        mccs.append(mcc)

        print(f"Accuracy Fold {i+1}: {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"MCC: {mcc:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(yTest, yPredictions))
        print("Classification Report:")
        print(classification_report(yTest, yPredictions))


    #output for BERT
    print("\n=== Cross-Validation Summary ===")
    print(f"Mean Accuracy: {np.mean(accuracies):.4f} (+/- {np.std(accuracies):.4f})")
    print(f"Mean Precision: {np.mean(precisions):.4f} (+/- {np.std(precisions):.4f})")
    print(f"Mean Recall: {np.mean(recalls):.4f} (+/- {np.std(recalls):.4f})")
    print(f"Mean F1 Score: {np.mean(f1_scores):.4f} (+/- {np.std(f1_scores):.4f})")
    print(f"Mean MCC: {np.mean(mccs):.4f} (+/- {np.std(mccs):.4f})")

if __name__ == "__main__":
    bert()