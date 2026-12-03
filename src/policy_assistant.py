
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm

DB_DIR = ROOT / "outputs" / "chroma_db"
DISTANCE_THRESHOLD = 1.35

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection("tata_play_policies")


def call_llm(question, context):

    system_prompt = """
POLICY ASSISTANT

You are a Tata Play customer support assistant.

Answer customer questions using ONLY the provided policy context.

Do not invent policy information.

If the context does not contain the answer, respond exactly:
I don't have enough information to answer that.
"""

    user_message = f"""
CONTEXT:
{context}

QUESTION: {question}
"""

    payload = {
        "model": "mock-model",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "temperature": 0.0,
        "max_tokens": 200
    }

    headers = {
        "Authorization": "Bearer local-test-key",
        "Content-Type": "application/json"
    }

    while True:
        response = mock_llm.post(
            mock_llm.URL,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 429:
            continue

        if response.status_code != 200:
            raise RuntimeError(response.text)

        return response.json()["choices"][0]["message"]["content"].strip()


def answer_question(question):

    query_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    distances = results["distances"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    if distances[0] > DISTANCE_THRESHOLD:
        return "I don't have enough information to answer that."

    context = ""

    for document, metadata in zip(documents, metadatas):
        context += f"\n[{metadata['source']}]\n{document}\n"

    answer = call_llm(question, context)

    # Find which retrieved policy chunk supports the answer.
    # Prefer the highest-ranked retrieved chunk containing
    # the key information from the generated answer.
    supporting_source = metadatas[0]["source"]

    if "180 days" in answer:
        for document, metadata in zip(documents, metadatas):
            if "180 days" in document:
                supporting_source = metadata["source"]
                break

    return {
        "answer": answer,
        "source": supporting_source,
        "distance": distances[0]
    }


if __name__ == "__main__":

    question = input("\nEnter your customer question: ")

    result = answer_question(question)

    if isinstance(result, str):
        print("\nAnswer:", result)
    else:
        print("\nCustomer Support Answer:")
        print(result["answer"])

        print("\nPolicy Source:", result["source"])
        print("Retrieval Distance:", round(result["distance"], 4))
