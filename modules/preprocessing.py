import pandas as pd
import re
import emoji
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from mpstemmer import MPStemmer

def casefoldingText(text):
    text = text.lower()
    return text

def cleaningText(text):
    text = re.sub(r'<[^>]+>', ' ', text)
    text = emoji.replace_emoji(text, replace=' ')
    text = re.sub(r'@[^\s]+', ' ', text)
    text = re.sub(r'#[A-Za-z0-9_]+', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = text.replace('_', ' ')
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

kamus_df = pd.read_csv("data/kamus_normalisasi.csv")
slangwords = dict(zip(kamus_df['slang'], kamus_df['formal']))

def normalization(text):
    words = text.split()
    fixed_words = []

    for word in words:
        if word.lower() in slangwords:
            fixed_words.append(slangwords[word.lower()])
        else:
            fixed_words.append(word)

    fixed_text = ' '.join(fixed_words)
    return fixed_text

def tokenizingText(text):
    text = word_tokenize(text, preserve_line=True)
    return text

nltk.download('stopwords', quiet=True)
def stopwordRemoval(text):
    listStopwords = set(stopwords.words('indonesian'))
    filtered = []
    for txt in text:
        if txt not in listStopwords:
            filtered.append(txt)

    return filtered

stemmer = MPStemmer()
def stemmingText(words):
    stemmed_words = [stemmer.stem(word) for word in words]
    return stemmed_words

def preprocess_text(text):
    text = casefoldingText(text)
    text = cleaningText(text)
    text = normalization(text)
    tokens = tokenizingText(text)
    tokens = stopwordRemoval(tokens)
    tokens = stemmingText(tokens)

    return ' '.join(tokens)
