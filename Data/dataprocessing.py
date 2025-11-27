import pandas as pd
import re

# Function to clean each message
def clean_message(text):
    # make lowercase
    text = text.lower()
    
    # remove extra spaces
    text = text.strip()
    
    # remove weird characters (keep letters, numbers, basic punctuation)
    text = re.sub(r'[^a-z0-9\s.,!?]', '', text)
    
    return text

# Function to load and clean the dataset
def load_and_clean_data(path):
    # read CSV
    df = pd.read_csv(path, encoding='latin-1')
    
    # rename columns if needed
    df = df.rename(columns={"v1": "label", "v2": "message"})
    
    # clean messages
    df["cleaned"] = df["message"].apply(clean_message)
    
    # simple features
    df["msg_length"] = df["cleaned"].apply(len)
    df["num_special"] = df["cleaned"].apply(lambda x: sum(not c.isalnum() and not c.isspace() for c in x))
    
    return df