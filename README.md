
# Tata Play Subscriber Retention & Support Copilot

## Project Overview

The Tata Play Subscriber Retention & Support Copilot is an end-to-end machine learning and Generative AI project designed to analyze subscriber behavior, predict churn, identify customer segments, estimate revenue at risk, and assist customer support teams using policy-based question answering.

This project uses synthetic Tata Play-style subscriber data and mock LLM responses. It is an academic capstone implementation and is not connected to Tata Play's actual customer systems.

## Project Objectives

- Build a data foundation using Python, Pandas and SQLite.
- Predict subscriber churn using machine learning.
- Segment subscribers based on viewing behavior, tenure and recharge amount.
- Estimate future recharge amounts and revenue at risk.
- Classify and extract information from customer support tickets.
- Build a Retrieval-Augmented Generation (RAG) policy assistant.
- Generate personalized retention recommendations for high-risk subscribers.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python 3.11 |
| Data processing | Pandas, NumPy |
| Database | SQLite |
| Machine Learning | Scikit-learn |
| Model persistence | Joblib |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| LLM integration | LangChain, supplied mock_llm |
| Structured validation | Pydantic |
| Version control | Git and GitHub |

## Project Architecture

```text
Raw Subscriber Data
        |
        v
Data Cleaning and Auditing
        |
        v
SQLite Database
        |
        +----------------------+
        |                      |
        v                      v
 Churn Prediction       Customer Segmentation
        |                      |
        v                      v
 Test Churn Scores      Subscriber Segments
        |                      |
        +----------+-----------+
                   |
                   v
           Spend Prediction
                   |
                   v
            Revenue at Risk
                   |
                   v
          Retention Priority
                   |
       +-----------+-----------+
       |                       |
       v                       v
 Ticket Processing       Policy RAG Assistant
       |                       |
       v                       v
 Classification       ChromaDB Retrieval
 Extraction                   |
       |                       v
       |                 Policy Answering
       |                       |
       +-----------+-----------+
                   |
                   v
             Retention Copilot
                   |
                   v
         Personalized Retention
              Recommendations
```

## Project Structure

```text
Tata Play Subscriber Retention & Support Copilot/
|
|-- data/
|   |-- raw/
|   |-- clean/
|   |-- policies/
|   |-- tata_play.db
|
|-- outputs/
|   |-- churn_model.joblib
|   |-- model_comparison.csv
|   |-- test_scores.csv
|   |-- segments.csv
|   |-- retention_priority.csv
|   |-- retention_briefs.jsonl
|   |-- ticket_classification_results.csv
|   |-- ticket_classification_metrics.csv
|   |-- ticket_extractions.csv
|   |-- policy_rag_evaluation.csv
|   |-- policy_rag_final_evaluation.csv
|   |-- chroma_db/
|
|-- sql/
|   |-- analysis_queries.sql
|
|-- src/
|   |-- clean_data.py
|   |-- create_database.py
|   |-- train_churn.py
|   |-- segment_customers.py
|   |-- train_spend.py
|   |-- classify_tickets.py
|   |-- extract_tickets.py
|   |-- build_policy_rag.py
|   |-- policy_assistant.py
|   |-- evaluate_policy_rag.py
|   |-- retention_copilot.py
|
|-- generate_data.py
|-- mock_llm.py
|-- requirements.txt
|-- README.md
```

## Part A: Data Foundation

### Data Generation

Synthetic datasets were generated for subscribers, recharges, plans and support tickets.

Generated data includes:

- 2,415 raw subscriber records.
- 13,055 raw recharge records.
- 150 support tickets.
- 6 subscription plans.
- 5 policy documents.

### Data Cleaning

Pandas was used to:

- Identify and handle duplicate subscriber records.
- Handle missing values.
- Standardize city names and categorical values.
- Convert recharge amounts into numeric values.
- Standardize recharge statuses.
- Remove duplicate recharge records.

Final cleaned datasets:

| Dataset | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,995 |
| Plans | 6 |

### SQLite Database

The cleaned datasets were stored in SQLite using three tables:

- subscribers
- recharges
- plans

Four SQL analysis queries were created to examine subscriber distribution, successful recharge amounts, plan-wise churn and support activity.

## Part B: Churn Prediction

Three classification algorithms were compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

### Data Preparation

- Target variable: `churned`
- Subscriber ID and future recharge amount were excluded from model features.
- Numerical missing values were handled using median imputation.
- Categorical missing values were handled using most-frequent imputation.
- Numerical features were standardized.
- Categorical features were one-hot encoded.
- Stratified train, validation and test splitting was used.

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Test | 480 |

### Validation Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 96.67% | 91.43% | 93.20% | 92.31% | 98.31% |
| Decision Tree | 96.25% | 91.26% | 91.26% | 91.26% | 94.35% |
| Random Forest | 96.04% | 89.62% | 92.23% | 90.91% | 97.91% |

Logistic Regression was selected based on its validation performance.

### Final Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 97.92% |
| Precision | 94.29% |
| Recall | 96.12% |
| F1 Score | 95.19% |
| ROC-AUC | 99.04% |

Saved outputs:

- `outputs/churn_model.joblib`
- `outputs/model_comparison.csv`
- `outputs/test_scores.csv`

## Part C: Customer Segmentation and Revenue at Risk

### Customer Segmentation

K-Means clustering was applied using exactly three features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

StandardScaler was used before clustering.

K values from 2 to 8 were evaluated using inertia and silhouette scores. K=4 was selected to provide four useful business-action segments.

### Customer Segments

| Segment | Subscribers | Average Recharge | Churn Rate |
|---|---:|---:|---:|
| Budget Customers | 593 | ₹301.33 | 22.43% |
| Loyal Regular Viewers | 543 | ₹559.73 | 13.44% |
| Premium Engaged Customers | 480 | ₹942.32 | 10.62% |
| At-Risk New Customers | 784 | ₹513.51 | 32.78% |

The generated `segments.csv` contains 2,400 subscriber records.

A new subscriber with 4 months of tenure, 15 viewing hours per week and a ₹520 recharge was classified as an At-Risk New Customer.

### Spend Prediction

Spend prediction was performed using active subscribers only (`churned = 0`).

The target variable was `next_cycle_recharge_inr`.

The following models were compared:

- Linear Regression
- Ridge Regression
- Lasso Regression

GridSearchCV was used to tune regularization parameters.

Coefficient stability was also examined using repeated subsampling.

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression | 0.8955 |

Ridge Regression showed lower coefficient variability in this experiment.

### Revenue at Risk

Revenue at risk was calculated as:

`Revenue at Risk = Churn Probability × Predicted Next Recharge`

The top 15 subscribers were selected for retention prioritization.

- Top 15 estimated revenue at risk: ₹15,250.89
- Subscribers actually churned among the top 15: 13

Saved outputs:

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

## Part D: Generative AI Support Copilot

### 1. Ticket Classification

Support tickets were classified using three prompting approaches:

- Weak Prompt
- Zero-Shot Prompt
- Few-Shot Prompt

### Classification Results

| Prompting Method | Correct Predictions | Accuracy |
|---|---:|---:|
| Weak Prompt | 0 / 146 | 0% |
| Zero-Shot | 123 / 146 | 84.25% |
| Few-Shot | 142 / 146 | 97.26% |

Few-shot prompting improved classification accuracy by approximately 13 percentage points compared with zero-shot prompting.

### 2. Ticket Information Extraction

Pydantic was used to validate structured ticket information.

Extracted fields include:

- Subscriber ID
- Ticket category
- Urgency
- Refund request

Validation errors were retried, and unresolved records were marked for manual review.

### 3. Policy-Based RAG Assistant

A Retrieval-Augmented Generation system was developed using:

- Sentence Transformers for text embeddings.
- ChromaDB for vector storage and retrieval.
- LangChain text splitting utilities.
- The supplied mock LLM for answer generation.

Five policy documents were split into 13 chunks and stored in ChromaDB.

The assistant retrieves relevant policy information and generates answers using the retrieved context.

It also rejects questions when the retrieved evidence is insufficient.

### RAG Evaluation

The policy evaluation dataset contained 16 questions:

- 12 answerable questions.
- 4 unanswerable questions.

| Evaluation | Result |
|---|---:|
| Correct policy sources | 12 / 12 |
| Expected facts found | 12 / 12 |
| Correct unanswerable rejections | 4 / 4 |

### 4. Retention Copilot

The Retention Copilot combines:

- Churn probability.
- Customer segment.
- Subscriber tenure.
- Failed recharges during the six-month dataset period.
- Revenue at risk.
- Retrieved retention policy information.

The mock LLM generates personalized retention recommendations.

### Retention Policy Rules

| Condition | Recommendation |
|---|---|
| High churn risk and 3 or more failed recharges | Auto-renew setup call and 7-day grace extension |
| High churn risk and tenure of at least 12 months | 15% discount on the next three recharges |
| High churn risk and tenure below 12 months | Free add-on pack for 2 months |

The supplied mock LLM is used for deterministic local testing.

Pydantic validates the generated retention briefs before they are saved.

### Final Retention Output

`outputs/retention_briefs.jsonl`

Validation results:

- 15 retention briefs generated.
- 15 unique subscribers.
- No missing required fields.
- All 15 recommendations cite the retention offers policy.

## Installation and Execution

### Requirements

- Python 3.11
- Windows, Linux or macOS
- pip

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd "Tata Play Subscriber Retention & Support Copilot"
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Generate synthetic data

```bash
python generate_data.py
```

### 5. Run the project scripts

Execute the scripts from the project root in the following order:

```bash
python src/clean_data.py
python src/create_database.py
python src/train_churn.py
python src/segment_customers.py
python src/train_spend.py
python src/classify_tickets.py
python src/extract_tickets.py
python src/build_policy_rag.py
python src/evaluate_policy_rag.py
python src/policy_assistant.py
python src/retention_copilot.py
```

The policy assistant accepts a customer question in the terminal.

The Retention Copilot generates 15 retention briefs in JSONL format.

## Limitations

- The datasets are synthetic and do not represent actual Tata Play customer records.
- Model performance on synthetic data may not generalize to real-world subscribers.
- The LLM responses use the supplied mock implementation for deterministic evaluation.
- The RAG assistant depends on the quality and coverage of the available policy documents.
- Revenue-at-risk estimates are model-based estimates, not actual financial losses.
- Retention recommendations are generated for demonstration and require business approval before real-world use.

## Conclusion

This project integrates data engineering, machine learning, customer segmentation, revenue analysis and Generative AI into a single subscriber retention and support workflow.

It demonstrates how predictive analytics and policy-grounded AI assistance can help identify high-risk subscribers, prioritize retention activities and support customer service operations.
