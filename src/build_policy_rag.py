from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_DIR = BASE_DIR / "data" / "policies"
DB_DIR = BASE_DIR / "outputs" / "chroma_db"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=60
)


def main():
    all_chunks = []

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    print("Policy files found:", len(policy_files))

    for file_path in policy_files:
        text = file_path.read_text(encoding="utf-8")
        chunks = splitter.split_text(text)

        print(f"{file_path.name}: {len(chunks)} chunks")

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": file_path.name,
                "chunk_id": index
            })

    print("\nTotal policy chunks:", len(all_chunks))

    print("\nLoading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Embedding model loaded!")

    documents = [item["text"] for item in all_chunks]
    embeddings = model.encode(documents).tolist()
    ids = [f"{item['source']}_{item['chunk_id']}" for item in all_chunks]
    metadatas = [
        {"source": item["source"], "chunk_id": item["chunk_id"]}
        for item in all_chunks
    ]

    client = chromadb.PersistentClient(path=str(DB_DIR))

    collection = client.get_or_create_collection(
        name="tata_play_policies"
    )

    if collection.count() > 0:
        client.delete_collection("tata_play_policies")
        collection = client.create_collection("tata_play_policies")

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("\nPolicy chunks stored in ChromaDB:", collection.count())
    print("Vector database location:", DB_DIR)


if __name__ == "__main__":
    main()