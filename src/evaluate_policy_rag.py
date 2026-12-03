import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.policy_assistant import answer_question

DATA_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_FILE = ROOT / "outputs" / "policy_rag_final_evaluation.csv"


def main():

    df = pd.read_csv(DATA_FILE)

    results = []

    print("POLICY RAG FINAL EVALUATION")
    print("Total questions:", len(df))

    for index, row in df.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        result = answer_question(question)

        if isinstance(result, str):
            answer = result
            source = "None"
            distance = None
        else:
            answer = result["answer"]
            source = result["source"]
            distance = result["distance"]

        is_answerable = pd.notna(expected_file)

        if is_answerable:
            source_correct = source == expected_file
            fact_correct = (
                str(expected_fact).lower() in answer.lower()
            )
            rejection_correct = False
        else:
            source_correct = False
            fact_correct = False
            rejection_correct = (
                answer == "I don't have enough information to answer that."
            )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "generated_answer": answer,
            "retrieved_source": source,
            "distance": distance,
            "source_correct": source_correct,
            "fact_correct": fact_correct,
            "rejection_correct": rejection_correct
        })

        print(f"\nQuestion {index + 1}: {question}")
        print("Answer:", answer)
        print("Source:", source)

    results_df = pd.DataFrame(results)

    results_df.to_csv(OUTPUT_FILE, index=False)

    answerable = results_df["expected_file"].notna()
    unanswerable = ~answerable

    print("\n========== FINAL RESULTS ==========")

    print(
        "Correct policy sources:",
        results_df.loc[answerable, "source_correct"].sum(),
        "/",
        answerable.sum()
    )

    print(
        "Expected facts found in answers:",
        results_df.loc[answerable, "fact_correct"].sum(),
        "/",
        answerable.sum()
    )

    print(
        "Correct unanswerable rejections:",
        results_df.loc[unanswerable, "rejection_correct"].sum(),
        "/",
        unanswerable.sum()
    )

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()