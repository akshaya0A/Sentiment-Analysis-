from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
from tqdm import tqdm
import torch
import pandas as pd

MODEL = "cardiffnlp/twitter-roberta-base-sentiment"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)

def polarity_scores_roberta(text):
    """
    Returns RoBERTa sentiment scores for a given text.
    """
    encoded_text = tokenizer(text, return_tensors='pt')
    output = model(**encoded_text)
    scores = output[0][0].detach().numpy()
    scores = softmax(scores)
    return {
        'roberta_neg': scores[0],
        'roberta_neu': scores[1],
        'roberta_pos': scores[2]
    }

def get_roberta_scores(df):
    """
    Returns a DataFrame with RoBERTa sentiment scores for each text in df.
    """
    res = {}
    for i, row in tqdm(df.iterrows(), total=len(df)):
        try:
            text = row['Text']
            myid = row['Id']
            scores = polarity_scores_roberta(text)
            res[myid] = scores
        except RuntimeError:
            print(f"Broke for id {myid}")
    
    results_df = pd.DataFrame(res).T.reset_index().rename(columns={'index': 'Id'})
    results_df = results_df.merge(df, how='left', on='Id')
    return results_df
