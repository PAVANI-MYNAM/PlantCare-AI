
import json
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.pinecone_store import (
    create_pinecone_index,
    NAMESPACE,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_BASE_PATH = (
    PROJECT_ROOT / "knowledge_base" / "disease_information.json"
)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

BATCH_SIZE = 50


# ==========================================================
# LOAD KNOWLEDGE BASE
# ==========================================================

def load_knowledge_base():

    if not KNOWLEDGE_BASE_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge base not found: {KNOWLEDGE_BASE_PATH}"
        )

    with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict) and "diseases" in data:
        data = data["diseases"]

    if isinstance(data, dict):
        records = [
            {"disease_class": name, **details}
            for name, details in data.items()
            if isinstance(details, dict)
        ]

    elif isinstance(data, list):
        records = data

    else:
        raise ValueError(
            "Knowledge base must contain a JSON list or dictionary."
        )

    if not records:
        raise ValueError("Knowledge base contains no disease records.")

    return records


# ==========================================================
# CREATE TEXT CHUNKS
# ==========================================================

def create_knowledge_chunks(records):

    chunks = []

    sections = [
        "symptoms",
        "causes",
        "prevention",
        "management",
    ]

    for record in records:

        disease_class = record.get(
            "disease_class",
            record.get("class_name", "Unknown")
        )

        plant = str(record.get("plant", "Unknown"))
        condition = str(record.get("condition", "Unknown"))

        for section in sections:

            content = record.get(section)

            if not content:
                continue

            if isinstance(content, list):
                content = " ".join(str(item) for item in content)
            else:
                content = str(content)

            text = (
                f"Plant: {plant}\n"
                f"Disease: {disease_class}\n"
                f"Condition: {condition}\n"
                f"{section.title()}: {content}"
            )

            safe_id = re.sub(
                r"[^a-zA-Z0-9_-]",
                "_",
                str(disease_class)
            )

            vector_id = f"{safe_id}_{section}"

            chunks.append({
                "id": vector_id,
                "text": text,
                "metadata": {
                    "disease_class": str(disease_class),
                    "plant": plant,
                    "condition": condition,
                    "section": section,
                    "text": text,
                    "source": "disease_information.json",
                }
            })

    if not chunks:
        raise ValueError(
            "No valid text chunks found in the knowledge base."
        )

    return chunks


# ==========================================================
# INITIALIZE EMBEDDING MODEL
# ==========================================================

def load_embedding_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("Embedding model loaded.")

    return model


# ==========================================================
# INGEST KNOWLEDGE INTO PINECONE
# ==========================================================

def ingest_knowledge_base():

    print("\n========================================")
    print("PLANTCARE AI - KNOWLEDGE BASE INGESTION")
    print("========================================")

    # Step 1: Load knowledge base
    print("\nLoading disease information...")

    records = load_knowledge_base()

    print("Disease records:", len(records))

    # Step 2: Create chunks
    print("\nCreating knowledge chunks...")

    chunks = create_knowledge_chunks(records)

    print("Total chunks:", len(chunks))

    # Step 3: Load embedding model
    model = load_embedding_model()

    # Step 4: Generate embeddings
    print("\nGenerating embeddings...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    if embeddings.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"got {embeddings.shape[1]}"
        )

    # Step 5: Connect to Pinecone
    print("\nConnecting to Pinecone...")

    index = create_pinecone_index()

    # Step 6: Prepare vectors
    vectors = []

    for chunk, embedding in zip(chunks, embeddings):

        vectors.append({
            "id": chunk["id"],
            "values": embedding.tolist(),
            "metadata": chunk["metadata"],
        })

    # Step 7: Upload vectors
    print("\nUploading vectors to Pinecone...")

    response = index.upsert(
        vectors=vectors,
        namespace=NAMESPACE,
        batch_size=BATCH_SIZE,
    )

    print("\nUpload completed.")

    # Step 8: Display index statistics
    stats = index.describe_index_stats()

    print("\n========== PINECONE SUMMARY ==========")
    print("Index dimension:", stats.dimension)
    print("Total vectors:", stats.total_vector_count)
    print("Namespace:", NAMESPACE)

    namespace_stats = stats.namespaces.get(NAMESPACE)

    if namespace_stats:
        print(
            "Namespace vector count:",
            namespace_stats.vector_count
        )

    print("\nKnowledge-base ingestion completed successfully.")

    return index


# ==========================================================
# RETRIEVE RELEVANT KNOWLEDGE
# ==========================================================


def retrieve_information(query, predicted_class=None, top_k=4):
    """
    Retrieve disease information from Pinecone.
    When predicted_class is provided, retrieve only
    information belonging to that exact disease class.
    """

    from sentence_transformers import SentenceTransformer
    from src.pinecone_store import create_pinecone_index, NAMESPACE

    # Reuse the embedding model between calls
    global _retrieval_model

    if "_retrieval_model" not in globals():
        _retrieval_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    # Convert query into an embedding
    query_embedding = _retrieval_model.encode(
        query
    ).tolist()

    # Connect to the existing Pinecone index
    index = create_pinecone_index()

    # Apply exact disease-class filtering
    metadata_filter = None

    if predicted_class:
        metadata_filter = {
            "disease_class": {
                "$eq": predicted_class
            }
        }

    # Search Pinecone
    response = index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=NAMESPACE,
        filter=metadata_filter,
        include_metadata=True
    )

    # Format results
    results = []

    for match in response.matches:
        metadata = match.metadata or {}

        results.append({
            "disease_class": metadata.get("disease_class"),
            "plant": metadata.get("plant"),
            "condition": metadata.get("condition"),
            "section": metadata.get("section"),
            "text": metadata.get("text"),
            "source": metadata.get("source"),
            "score": match.score
        })

    return results


    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    model = load_embedding_model()

    index = create_pinecone_index()

    search_query = query

    if predicted_class:
        search_query = (
            f"Plant disease: {predicted_class}. "
            f"Question: {query}"
        )

    query_embedding = model.encode(
        search_query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    results = index.query(
    vector=query_embedding.tolist(),
    top_k=top_k,
    namespace=NAMESPACE,
    filter={
        "disease_class": {
            "$eq": predicted_class
        }
    } if predicted_class else None,
    include_metadata=True,
)

    retrieved_chunks = []

    for match in results.matches:

        metadata = match.metadata or {}

        retrieved_chunks.append({
            "text": metadata.get("text", ""),
            "disease_class": metadata.get("disease_class", ""),
            "section": metadata.get("section", ""),
            "score": float(match.score),
        })

    return retrieved_chunks


# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":
    ingest_knowledge_base()
