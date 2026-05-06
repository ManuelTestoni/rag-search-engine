from utils import preprocess_text, load_movies
import pickle as pkl
import os
from collections import Counter
import math



# Class implementing inverted index
class InvertedIndex:
    # Two dictionaries to store the index and the mapping of document id to document text
    index = {}
    docmap = {}
    # Term frequency is a dictionary that stores id and counter dictionary
    term_frequency = {}
    def __init__(self,index, docmap, term_frequency):
        self.index = index
        self.docmap = docmap
        self.term_frequency = term_frequency

    def __add_document(self, doc_id, text):
        text = preprocess_text(text)
        # Mapping of document id to document text
        self.docmap[doc_id] = text
        freq = Counter(text)
        self.term_frequency[doc_id] = freq

        for word in text:
            if word not in self.index:
                # We treat word as key and value is the set of document
                # in which the word appears.
                self.index[word] = set()
            self.index[word].add(doc_id)

    def get_documents(self, term):
        # Preprocess the term to match the indexed keys (e.g., stemming)
        preprocessed_terms = preprocess_text(term)
        if not preprocessed_terms:
            return []
        term_key = preprocessed_terms[0]
        # Return the sorted list of document ids that contain the term
        documents = self.index.get(term_key, set())
        return sorted(documents)
    
    # Iterate over all the documents
    # add them to both dictionaries
    def build(self):
        movies = load_movies()

        for m in movies:
            text = m['title'] + " " + m['description']
            self.__add_document(str(m['id']), text)

    def save(self):

        #Create cahce directory if it doesn't exist
        if not os.path.exists('cache'):
            os.makedirs('cache')

        with open('cache/index.pkl', 'wb') as f:
            pkl.dump(self.index, f)
        with open('cache/docmap.pkl', 'wb') as f:
            pkl.dump(self.docmap, f)
        with open('cache/term_frequency.pkl', 'wb') as f:
            pkl.dump(self.term_frequency, f)
        
    def load(self):
        if not os.path.exists('cache/index.pkl') or not os.path.exists('cache/docmap.pkl'):
            raise FileNotFoundError("Inverted index not found in cache. Please build the index first.")
        
        with open('cache/index.pkl', 'rb') as f:
            self.index = pkl.load(f)
        with open('cache/docmap.pkl', 'rb') as f:
            self.docmap = pkl.load(f)
        with open('cache/term_frequency.pkl', 'rb') as f:
            self.term_frequency = pkl.load(f)
        
    def get_tf(self, doc_id, term):
        # If the term is more than one token raise exception
        if len(term.split()) > 1:
            raise ValueError("Term must be a single token")

        # Return term frequency
        frequency = self.term_frequency.get(doc_id, Counter())
        return frequency.get(term.lower(), 0)
        

    def get_idf(self, term):
        doc = self.get_documents(term)
        total_doc = len(self.docmap)

        return math.log((total_doc + 1) / (len(doc) + 1))
    
    def get_tf_idf(self, term, id):
        tf = self.get_tf(id, term)
        idf = self.get_idf(term)
        return tf*idf
               