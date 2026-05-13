import json
import pathlib
import string
from nltk.stem import PorterStemmer

JSON_DIR = pathlib.Path("data")

def preprocess_text(query):
    stemmer = create_stemmer()

    with open('data/stopwords.txt', 'r') as sw_file:
        stopwords = sw_file.read().splitlines()
    query = query.lower()
    query = ''.join(ch for ch in query if ch not in string.punctuation)
    query = query.split()
    query = [word for word in query if word not in stopwords]
    query = [stemmer.stem(w) for w in query]

    return query

def create_stemmer():
    stemmer = PorterStemmer()
    return stemmer

def load_movies():
    with open(JSON_DIR / "movies.json", "r") as f:
        data = json.load(f)
        movie = data["movies"]
        return movie
