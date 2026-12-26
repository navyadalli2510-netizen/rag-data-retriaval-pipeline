import argparse
from pathlib import Path
from retrieval.document_loader import load_file, split_text
from retrieval.vector_store import add_chunks
from retrieval.strategies import similarity_search, similarity_with_score, mmr_search, keyword_search

DATA_DIR = Path("data")

def ingest():
    DATA_DIR.mkdir(exist_ok=True)
    total = 0
    for path in DATA_DIR.iterdir():
        if path.is_file() and path.suffix.lower() in {".txt", ".pdf"}:
            text = load_file(str(path))
            chunks = split_text(text)
            total += add_chunks(chunks, path.name)
            print(f"{path.name}: added {len(chunks)} chunks")
    print(f"Total chunks added: {total}")

def search(args):
    if args.strategy == "similarity":
        results = similarity_search(args.query, args.k)
    elif args.strategy == "score":
        results = similarity_with_score(args.query, args.k)
    elif args.strategy == "mmr":
        results = mmr_search(args.query, args.k)
    else:
        results = keyword_search(args.keyword or args.query, args.k)
    if not results:
        print("No results found. Add documents and run: python main.py ingest")
        return
    for number, item in enumerate(results, 1):
        print(f"\nResult {number} | Source: {item['source']} | Distance: {item['distance']}")
        print(item["text"])

def main():
    parser = argparse.ArgumentParser(description="RAG Data Retrieval Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("ingest", help="Load files from data/ into ChromaDB")
    search_parser = subparsers.add_parser("search", help="Retrieve relevant chunks")
    search_parser.add_argument("query")
    search_parser.add_argument("--strategy", choices=["similarity", "score", "mmr", "keyword"], default="similarity")
    search_parser.add_argument("--k", type=int, default=3)
    search_parser.add_argument("--keyword")
    args = parser.parse_args()
    if args.command == "ingest":
        ingest()
    else:
        if args.k < 1:
            parser.error("--k must be at least 1")
        search(args)

if __name__ == "__main__":
    main()
