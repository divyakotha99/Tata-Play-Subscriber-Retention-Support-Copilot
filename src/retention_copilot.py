
import sys
import json
from pathlib import Path

import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm

OUTPUT_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "data"

# Pydantic validation for the generated retention recommendation
class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: str = Field(pattern="^(High|Medium|Low)$")
    recommended_action: str
    policy_source: str


print("Loading project data...")

priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
subscribers = pd.read_csv(DATA_DIR / "clean" / "subscribers_clean.csv")
recharges = pd.read_csv(DATA_DIR / "clean" / "recharges_clean.csv")

# Calculate failed recharges during the six-month dataset period
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])
reference_date = recharges["recharge_date"].max()
six_month_start = reference_date - pd.DateOffset(months=6)

failed = recharges[
    (recharges["recharge_date"] >= six_month_start)
    & (recharges["recharge_date"] <= reference_date)
    & (recharges["status"] == "failed")
]

failed_counts = failed.groupby("subscriber_id").size()

priority["failed_recharges_6m"] = (
    priority["subscriber_id"]
    .map(failed_counts)
    .fillna(0)
    .astype(int)
)

# Add subscriber tenure
priority = priority.merge(
    subscribers[["subscriber_id", "tenure_months"]],
    on="subscriber_id",
    how="left"
)

# Load policy chunks from ChromaDB
print("Loading policy retrieval system...")

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(
    path=str(OUTPUT_DIR / "chroma_db")
)

collection = client.get_collection("tata_play_policies")

query = (
    "retention offer eligibility high churn risk loyalty discount "
    "free add-on auto-renew setup call grace extension 180 days"
)

embedding = model.encode([query]).tolist()

retrieved = collection.query(
    query_embeddings=embedding,
    n_results=13
)

policy_context = ""

for document, metadata in zip(
    retrieved["documents"][0],
    retrieved["metadatas"][0]
):
    if metadata["source"] == "retention_offers_policy.txt":
        policy_context += (
            f"\n[{metadata['source']}]\n{document}\n"
        )

if not policy_context:
    raise RuntimeError("Retention policy was not retrieved from ChromaDB.")

# Generate a brief using the supplied mock LLM
def generate_brief(row):
    probability = float(row["churn_probability"])

    if probability >= 0.70:
        risk_band = "High"
    elif probability >= 0.40:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    user_message = f"""
subscriber_id: {row['subscriber_id']}
risk_band: {risk_band}
tenure_months: {int(row['tenure_months'])}
failed_recharges_6m: {int(row['failed_recharges_6m'])}

POLICY CONTEXT:
{policy_context}
"""

    system_prompt = """
RETENTION BRIEF

Generate a retention recommendation using the supplied subscriber facts
and policy context. Do not invent policy rules.
Return valid JSON with subscriber_id, risk_band,
recommended_action, and policy_source.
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

        break

    response_text = response.json()["choices"][0]["message"]["content"]

    brief = RetentionBrief.model_validate_json(response_text)

    return {
        "subscriber_id": brief.subscriber_id,
        "churn_probability": probability,
        "risk_band": brief.risk_band,
        "revenue_at_risk_inr": float(row["revenue_at_risk_inr"]),
        "segment_name": row["segment_name"],
        "tenure_months": int(row["tenure_months"]),
        "failed_recharges_6m": int(row["failed_recharges_6m"]),
        "recommended_action": brief.recommended_action,
        "policy_source": brief.policy_source
    }


print("Generating retention briefs...")

mock_llm.reset()

results = []

for _, row in priority.iterrows():
    brief = generate_brief(row)
    results.append(brief)
    print(
        f"Generated: {brief['subscriber_id']} "
        f"| Risk: {brief['risk_band']}"
    )

output_path = OUTPUT_DIR / "retention_briefs.jsonl"

with open(output_path, "w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result) + "\n")

print("\nRetention Copilot completed!")
print("Total briefs generated:", len(results))
print("Saved to:", output_path)
