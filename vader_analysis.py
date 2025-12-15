import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from tqdm import tqdm
import pandas as pd

nltk.download('vader_lexicon')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

sia = SentimentIntensityAnalyzer()

def get_vader_scores(df):
    """
    Returns a DataFrame with VADER sentiment scores for each text in df.
    """
    res = {}
    for i, row in tqdm(df.iterrows(), total=len(df)):
        text = row['Text']
        myid = row['Id']
        res[myid] = sia.polarity_scores(text)
    
    vaders = pd.DataFrame(res).T.reset_index().rename(columns={'index': 'Id'})
    vaders = vaders.merge(df, how='left', on='Id')
    return vaders
