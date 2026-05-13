from utils import preprocess_text, load_movies
import pickle as pkl
import os
from collections import Counter
import math
from constants import BM25_K1, BM25_B



# Class implementing inverted index
class InvertedIndex:
    # Two dictionaries to store the index and the mapping of document id to document text
    index = {}
    docmap = {}
    # Term frequency is a dictionary that stores id and counter dictionary
    term_frequency = {}
    doc_lenghts = {}

    def __init__(self,index, docmap, term_frequency, doc_lenghts):
        self.index = index
        self.docmap = docmap
        self.term_frequency = term_frequency
        self.doc_lenghts = doc_lenghts

    def __add_document(self, doc_id, text):
        text = preprocess_text(text)
        # Mapping of document id to document text
        self.docmap[doc_id] = text
        freq = Counter(text)
        self.term_frequency[doc_id] = freq

        count = 0
        for word in text:
            count +=1
            if word not in self.index:
                # We treat word as key and value is the set of document
                # in which the word appears.
                self.index[word] = set()
            
            self.index[word].add(doc_id)
        self.doc_lenghts[doc_id] = count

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
        with open('cache/doc_lenghts.pkl', 'wb') as f:
            pkl.dump(self.doc_lenghts, f)
        
    def load(self):
        if not os.path.exists('cache/index.pkl') or not os.path.exists('cache/docmap.pkl'):
            raise FileNotFoundError("Inverted index not found in cache. Please build the index first.")
        
        with open('cache/index.pkl', 'rb') as f:
            self.index = pkl.load(f)
        with open('cache/docmap.pkl', 'rb') as f:
            self.docmap = pkl.load(f)
        with open('cache/term_frequency.pkl', 'rb') as f:
            self.term_frequency = pkl.load(f)
        with open('cache/doc_lenghts.pkl', 'rb') as f:
            self.doc_lenghts = pkl.load(f)
        
    def get_tf(self, doc_id, term):
        # If the term is more than one token raise exception
        if len(term.split()) > 1:
            raise ValueError("Term must be a single token")

        preprocessed_terms = preprocess_text(term)
        if not preprocessed_terms:
            return 0
        term_key = preprocessed_terms[0]

        # Return term frequency
        frequency = self.term_frequency.get(doc_id, Counter())
        return frequency.get(term_key, 0)
        

    def get_idf(self, term):
        doc = self.get_documents(term)
        total_doc = len(self.docmap)

        return math.log((total_doc + 1) / (len(doc) + 1))
    
    def get_tf_idf(self, term, id):
        tf = self.get_tf(id, term)
        idf = self.get_idf(term)
        return tf*idf

    def get_bm25_idf(self, term: str) -> float:
        
        if len(term.split()) > 1:
            raise ValueError("Term must be a single token")

        doc = self.get_documents(term)
        total_doc = len(self.docmap)
        return math.log((total_doc - len(doc) + 0.5) / (len(doc) + 0.5) + 1)
    
    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        tf = self.get_tf(doc_id, term)
        # Length normalization factor
        length_norm = 1 - b + b * (self.doc_lenghts[doc_id] / self.__get_avg_doc_length())

        tf_component = (tf * (k1 + 1)) / (tf + k1 * length_norm)

        return tf_component
    
    def __get_avg_doc_length(self):
        total_length = sum(self.doc_lenghts.values())
        num_docs = len(self.doc_lenghts)

        if(num_docs == 0):
            return 0.0
        
        return total_length / num_docs
    
    def bm25(self, doc_id, term):
        tf = self.get_bm25_tf(doc_id, term)
        idf = self.get_bm25_idf(term)
        return tf * idf
    
    def bm25_search(self, query, limit):
        query = preprocess_text(query)
        scores = {}
        # For every document for every term in query calculate
        # new BM25 score.
        for doc in self.docmap.keys():
            score = 0
            for term in query:
                score += self.bm25(doc, term)
            scores[doc] = score

        #Sorting the scores
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        #Limiting the returned results
        return sorted_scores[:limit]
    
