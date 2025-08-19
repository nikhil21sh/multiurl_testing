# cache_model.py
from sentence_transformers import SentenceTransformer

def main():
    """Downloads and caches the SentenceTransformer model during the build process."""
    print("Downloading and caching model 'all-MiniLM-L6-v2'...")
    SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    print("Model cached successfully.")

if __name__ == "__main__":
    main()