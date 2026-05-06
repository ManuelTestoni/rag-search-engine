import argparse
import pickle as pkl
from utils import preprocess_text
from inverted_index import InvertedIndex
import os
from utils import load_movies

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
            index = InvertedIndex({},{},{})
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
            # Creating an instance of inverted index
            index = InvertedIndex({},{},{})
            # Building it
            index.load()

            doc_id = args.id
            term = args.term
            frequency = index.get_tf(doc_id, term)
            print(f"Term frequency of '{term}' in document '{doc_id}' is: {frequency}")

        case "idf":
            index = InvertedIndex({},{},{})
            
            index.load()
            term = args.term
            idf = index.get_idf(term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        
        case "tfidf":
            index = InvertedIndex({},{},{})

            index.load()
            term = args.term
            id = args.id
            tf_idf = index.get_tf_idf(term, id)
            print(f"TF-IDF score of '{term}' in document '{id}': {tf_idf:.2f}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()