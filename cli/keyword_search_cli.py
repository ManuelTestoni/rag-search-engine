import argparse
import json 
import pathlib
import string
from nltk.stem import PorterStemmer

JSON_DIR = pathlib.Path("data")

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    with open(JSON_DIR / "movies.json", "r") as f:
        data = json.load(f)
        movie = data["movies"]

    #List of movie retrieved
    found_movies = []
    # Needed to number the movies in output
    counter = 1

    #Copy of args query to print it
    query_copy = args.query
    #Preprocess the query
    args.query = preprocess_test(args.query)
    
    match args.command:
        case "search":
            print("Searching for: " + query_copy)
            for m in movie:
                copy = m['title']
                copy = preprocess_test(copy)
                for word in args.query:
                    if any(word in title_token or title_token in word for title_token in copy):
                        found_movies.append(m)
                        break
            
            #Order the list by the id of the movie
            found_movies.sort(key=lambda x: x['id'])
            #Truncate the list to 5 items
            for m in found_movies[:5]:
                print(str(counter)+'.', m['title'])
                counter +=1

        case _:
            parser.print_help()

def preprocess_test(query):

    stemmer = create_stemmer()

    with open('data/stopwords.txt', 'r') as sw_file:
        stopwords = sw_file.read().splitlines()
    query = query.lower()
    query = ''.join(ch for ch in query if ch not in string.punctuation)
    query = query.split()
    query = [word for word in query if word not in stopwords]
    for w in query:
        stemmer.stem(w)
    return query

def create_stemmer():
    stemmer = PorterStemmer()
    return stemmer

if __name__ == "__main__":
    main()