import sys
import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm

DATA = ROOT / "data" / "raw"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)


# Pydantic validation model
class TicketExtraction(BaseModel):

    subscriber_id: str | None = None

    category: str = Field(
        pattern=r"^(billing|signal|plan_change|cancellation)$"
    )

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


# Load tickets
tickets = pd.read_csv(DATA / "tickets.csv")

print("TICKET EXTRACTION STARTED")
print("Total tickets:", len(tickets))


# API call with automatic rate-limit handling
rate_limit_count = 0


def call_llm(messages):

    global rate_limit_count

    payload = {
        "model": "mock-model",
        "messages": messages,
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
            rate_limit_count += 1
            continue

        if response.status_code != 200:
            raise RuntimeError(response.text)

        return response.json()["choices"][0]["message"]["content"]


# Extraction instructions
system_prompt = """
TICKET EXTRACTOR

Extract the following information from the customer ticket:
subscriber_id, category, urgency, wants_refund.

Return only a valid JSON object.

Allowed categories:
billing, signal, plan_change, cancellation.

Urgency must be an integer from 1 to 5.
wants_refund must be true or false.
"""


mock_llm.reset()

results = []

first_try_success = 0
retry_success = 0
manual_review = 0

initial_json_failures = 0
initial_schema_failures = 0


# Process each ticket
for index, row in tickets.iterrows():

    ticket_text = str(row["text"]).strip()

    if ticket_text in ("", "..."):
        manual_review += 1
        continue

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ticket_text}
    ]

    # First extraction attempt
    response_text = call_llm(messages)

    try:

        extracted_json = json.loads(response_text)

        validated = TicketExtraction.model_validate(extracted_json)

        first_try_success += 1

    except json.JSONDecodeError:

        initial_json_failures += 1

        validated = None

    except ValidationError:

        initial_schema_failures += 1

        validated = None

    # Retry if first attempt failed
    if validated is None:

        retry_messages = messages + [
            {
                "role": "user",
                "content": (
                    "VALIDATION ERROR: Your previous response was invalid. "
                    "Return a valid JSON object with all required fields "
                    "and correct values."
                )
            }
        ]

        retry_response = call_llm(retry_messages)

        try:

            retry_json = json.loads(retry_response)

            validated = TicketExtraction.model_validate(retry_json)

            retry_success += 1

        except (json.JSONDecodeError, ValidationError):

            manual_review += 1
            continue

    # Save validated record
    results.append({
        "ticket_id": row["ticket_id"],
        "subscriber_id": validated.subscriber_id,
        "category": validated.category,
        "urgency": validated.urgency,
        "wants_refund": validated.wants_refund
    })


# Save results
results_df = pd.DataFrame(results)

output_file = OUTPUTS / "ticket_extractions.csv"

results_df.to_csv(output_file, index=False)


# Print evaluation summary
print("\nEXTRACTION RESULTS")

print("Total tickets:", len(tickets))
print("Successfully extracted:", len(results_df))
print("First-try successes:", first_try_success)
print("Retry successes:", retry_success)
print("Manual review required:", manual_review)

print("\nINITIAL VALIDATION FAILURES")
print("Invalid JSON:", initial_json_failures)
print("Schema validation failures:", initial_schema_failures)

print("\nRATE LIMITING")
print("Rate-limit recoveries:", rate_limit_count)

print("\nEXTRACTED CATEGORY COUNTS")
print(results_df["category"].value_counts())

print("\nExtraction file saved:", output_file)
