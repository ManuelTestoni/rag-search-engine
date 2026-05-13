import argparse
import pickle as pkl
from utils import preprocess_text
from inverted_index import InvertedIndex
import os
from utils import load_movies
from constants import BM25_K1, BM25_B

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using inverted index")
    search_parser.add_argument("query", type=str, help="Search query")
    
    subparsers.add_parser("build", help="Build inverted index")
    
    tf_parser = subparsers.add_parser("tf", help="Get term frequency")
    tf_parser.add_argument("id", type=str, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to get frequency for")

    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency")
    idf_parser.add_argument("term", type=str, help="Term to get IDF for")

    tf_idf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF score")
    tf_idf_parser.add_argument("id", type=str, help="Document ID")
    tf_idf_parser.add_argument("term", type=str, help="Term to get TF-IDF score for")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25_tf_parser = subparsers.add_parser(
  "bm25tf", help="Get BM25 TF score for a given document ID and term")
    
    bm25_tf_parser.add_argument("doc_id", type=str, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs='?', default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs='?', default=BM25_B, help="Tunable BM25 b parameter")

    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("--limit", type=int, default=5, help="Number of top results to return")

    args = parser.parse_args()

    match args.command:
        case "search":

            # Check index existance
            if not (os.path.exists('cache/index.pkl') and os.path.exists('cache/docmap.pkl')):
                raise FileNotFoundError("Inverted index not found in cache. Please build the index first.")

            # Load inverted index from cache
            with open('cache/index.pkl', 'rb') as f:
                index_dict = pkl.load(f)

            # Load movies for original titles
            movies = load_movies()
            movie_by_id = {m['id']: m['title'] for m in movies}

            # Preprocess query
            query_terms = preprocess_text(args.query)

            # Iterate tokens, collect up to 5 unique document ids
            found_doc_ids = set()
            for term in query_terms:
                if len(found_doc_ids) >= 5:
                    break
                docs = index_dict.get(term, set())
                found_doc_ids.update(docs)

            # Convert to sorted list, take first 5
            docs = sorted(list(found_doc_ids))[:5]

            # Print document titles and ids
            for doc_id in docs:
                title = movie_by_id.get(doc_id, "Unknown")
                print(f"ID: {doc_id}, Title: {title}")

        case "build":
            # Creating an instance of inverted index
            index = InvertedIndex({},{},{},{})
            # Building it
            index.build()
            # Saving it
            index.save()

            # Search for 'merida' in the index
            query_terms = preprocess_text('merida')
            found_doc_ids = set()
            for term in query_terms:
                docs = index.index.get(term, set())
                found_doc_ids.update(docs)

            docs = sorted(list(found_doc_ids))
            print(f"First document for token 'merida' = {docs[0]}")

        case "tf":
            doc_id = args.id
            term = args.term
            tf = tf(id, term)
            print(f"Term frequency of '{term}' in document '{doc_id}' is: {tf}")

        case "idf":
            
            term = args.term
            idf = idf(term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        
        case "tfidf":
            
            term = args.term
            id = args.id
            tf_idf = tf_idf(term, id)
            print(f"TF-IDF score of '{term}' in document '{id}': {tf_idf:.2f}")

        case "bm25idf":
            term = args.term
            bm25idf = bm25_idf(term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case "bm25tf":
            term = args.term
            doc_id = args.doc_id
            k1 = args.k1
            b = args.b
            bm25tf = bm25_tf(doc_id, term, k1,b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}")

        case "bm25search":
            query = args.query
            limit = args.limit
            bm25_search(query, limit)


        case _:
            parser.print_help()

def tf(doc_id, term):
    # Creating an instance of inverted index
    index = InvertedIndex({},{},{},{})
    # Building it
    index.load()
    return index.get_tf(doc_id, term)

def idf(term):
    index = InvertedIndex({},{},{},{})
    index.load()
    return index.get_idf(term)

def tf_idf(term, id):
    index = InvertedIndex({},{},{},{})
    index.load()
    return index.get_tf_idf(term, id)

def bm25_idf(term):
    index = InvertedIndex({},{},{},{})
    index.load()
    return index.get_bm25_idf(term)

def bm25_tf(doc_id, term, k1, b):
    index = InvertedIndex({},{},{},{})
    index.load()
    return index.get_bm25_tf(doc_id, term, k1, b)

def bm25_search(query, limit):
    index = InvertedIndex({},{},{},{})
    index.load()
    results = index.bm25_search(query, limit)

    movies = load_movies()
    movie_by_id = {str(m['id']): m['title'] for m in movies}

    count = 0
    for doc_id, score in results:
        count +=1
        title = movie_by_id.get(str(doc_id), "Unknown") 
        print(f"{count}.  ({doc_id}) {title} - Score: {score:.2f}")


if __name__ == "__main__":
    main()