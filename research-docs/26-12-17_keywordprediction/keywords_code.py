# package documentation: https://maartengr.github.io/KeyBERT/; https://pypi.org/project/keybert/
# author github repo: https://github.com/MaartenGr/KeyBERT


#create virtual environment (powershell): python -m venv .myvenv
#activate virtual environment (powershell): .\.myvenv\Scripts\Activate.ps1
#python  (avviare codice python >>> su python terminal)


import subprocess
import sys

print(sys.executable)  #verify venv from python terminal
print(sys.version)  #verify Python version: 3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]


## dependencies
#from powershell: pip install pandas keybert==0.9.0 scikit-learn keyphrase-vectorizers sentence-transformers==6.3.0 torch==2.13.0
import pandas as pd
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
import spacy
from keyphrase_vectorizers import KeyphraseCountVectorizer


#set working directory
Path.cwd()
wd = ""  #add your own wd

doc = pd.read_csv(Path(wd, "data/documents.csv"), sep=";")  #upload your own documents
doc.dtypes

doc["abstract"]  #abstract is a column of documents
abstracts = doc["abstract"].fillna("")  #just in case there are NAs
abstracts = doc["abstract"].tolist()  #KeyBERT requires list input
type(abstracts)

minilm = KeyBERT("all-MiniLM-L6-v2")  #suggested by KeyBERT author

keywords1 = minilm.extract_keywords(abstracts,
    keyphrase_ngram_range=(1, 2), stop_words="english")
print(pd.Series(keywords1))

cvectorizer = CountVectorizer(
  ngram_range=(1, 2), stop_words="english")
keywords2 = minilm.extract_keywords(abstracts,
  vectorizer = cvectorizer)
print(pd.Series(keywords2))

spacy.load('en_core_web_sm')
kvectorizer = KeyphraseCountVectorizer(
  spacy_pipeline='en_core_web_sm', 
  pos_pattern='<ADJ.*>*<N.*>+', 
  stop_words="english")
  
keywords3 = minilm.extract_keywords(abstracts, 
  vectorizer = kvectorizer)
print(pd.Series(keywords3))


## extra steps for keyword diversification
keywords3_maxsum = doc["abstract"].apply(minilm.extract_keywords, 
                                        vectorizer=kvectorizer,  #max sum distance
                                        use_maxsum=True, nr_candidates=20, top_n=5)
print(pd.Series(keywords3_maxsum))

keywords3_maxmr = doc["abstract"].apply(minilm.extract_keywords, 
                                        vectorizer=kvectorizer,  #maximal marginal relevance (diversity values can be modified)
                                        use_mmr=True, diversity=0.7)
print(pd.Series(keywords3_maxmr))
