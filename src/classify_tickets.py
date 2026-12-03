
import sys
from pathlib import Path

import pandas as pd

# Make the project root accessible
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm

DATA = ROOT / "data" / "raw"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

# Load ticket dataset
tickets = pd.read_csv(DATA / "tickets.csv")

# Remove unreadable tickets
tickets["text"] = tickets["text"].fillna("").astype(str).str.strip()

readable = tickets[
    ~tickets["text"].isin(["", "..."])
].copy()

print("TICKET DATA LOADED")
print("Total tickets:", len(tickets))
print("Readable tickets:", len(readable))
print("Unreadable tickets:", len(tickets) - len(readable))

# Load few-shot examples
examples = pd.read_csv(DATA / "few_shot_examples.csv")

# Allowed categories
LABELS = ["billing", "signal", "plan_change", "cancellation"]


# Function to call the mock LLM
def call_llm(system_prompt, ticket_text):

    payload = {
        "model": "mock-model",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ticket_text}
        ],
        "temperature": 0.0,
        "max_tokens": 100
    }

    headers = {
        "Authorization": "Bearer local-test-key",
        "Content-Type": "application/json"
    }

    # Retry automatically if rate limited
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


# Extract category from model response
def extract_label(response):

    cleaned = response.strip().lower()

    if cleaned in LABELS:
        return cleaned

    for label in LABELS:
        if label.replace("_", " ") in cleaned:
            return label

    return "unclassified"


# Three classification approaches
weak_prompt = """
You are a helpful assistant.
Read the customer message and tell me what it is about.
"""

zero_shot_prompt = """
TICKET CLASSIFIER

Classify the customer ticket into exactly one category:
billing, signal, plan_change, cancellation.

Return only the label. Do not provide explanations.
"""

# Prepare few-shot examples
example_text = ""

for _, row in examples.iterrows():

    ticket = str(row["text"]).replace("\n", " ").strip()
    label = str(row["label"]).strip()

    example_text += (
        f"Ticket: {ticket}\n"
        f"Label: {label}\n"
    )

few_shot_prompt = f"""
TICKET CLASSIFIER

Learn from these labeled examples:

{example_text}

Classify the new customer ticket into exactly one category:
billing, signal, plan_change, cancellation.

Return only the label.
"""


# Run each classification approach
strategies = {
    "Weak Prompt": weak_prompt,
    "Zero-Shot": zero_shot_prompt,
    "Few-Shot": few_shot_prompt
}

all_results = []
metrics = []

for strategy_name, system_prompt in strategies.items():

    print(f"\nRUNNING {strategy_name.upper()} CLASSIFICATION")

    mock_llm.reset()

    correct = 0
    predictions = []

    for _, row in readable.iterrows():

        ticket_text = str(row["text"])
        actual = str(row["true_category"]).strip()

        response = call_llm(system_prompt, ticket_text)
        predicted = extract_label(response)

        if predicted == actual:
            correct += 1

        predictions.append({
            "ticket_id": row["ticket_id"],
            "subscriber_id": row["subscriber_id"],
            "true_category": actual,
            "predicted_category": predicted,
            "strategy": strategy_name
        })

    accuracy = correct / len(readable)

    all_results.extend(predictions)

    metrics.append({
        "strategy": strategy_name,
        "correct_predictions": correct,
        "total_tickets": len(readable),
        "accuracy": accuracy
    })

    print("Correct predictions:", correct)
    print("Total readable tickets:", len(readable))
    print("Accuracy:", round(accuracy * 100, 2), "%")


# Save detailed predictions
results_df = pd.DataFrame(all_results)

results_file = OUTPUTS / "ticket_classification_results.csv"
results_df.to_csv(results_file, index=False)

# Save comparison metrics
metrics_df = pd.DataFrame(metrics)

metrics_file = OUTPUTS / "ticket_classification_metrics.csv"
metrics_df.to_csv(metrics_file, index=False)

print("\nCLASSIFICATION COMPARISON")
print(metrics_df.to_string(index=False))

print("\nClassification results saved:", results_file)
print("Classification metrics saved:", metrics_file)
