import nltk
nltk.download("punkt")
from nltk.tokenize import sent_tokenize

def segment_text(text):
    return sent_tokenize(text)
