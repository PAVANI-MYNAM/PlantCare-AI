
import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "plantcare-ai")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "plant-disease")

EMBEDDING_DIMENSION = 384


def create_pinecone_index():

    if not PINECONE_API_KEY:
        raise ValueError(
            "PINECONE_API_KEY is missing. Check your .env file."
        )

    # Initialize Pinecone
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Check existing indexes
    existing_indexes = pc.list_indexes().names()

    if INDEX_NAME not in existing_indexes:

        print("Creating Pinecone index...")

        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        print("Pinecone index created successfully.")

    else:
        print("Pinecone index already exists.")

    # Connect to index
    index = pc.Index(INDEX_NAME)

    print("\nPinecone connection successful!")
    print("Index name:", INDEX_NAME)
    print("Namespace:", NAMESPACE)

    return index


if __name__ == "__main__":
    create_pinecone_index()
