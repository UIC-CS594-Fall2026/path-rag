# CS 594: Vector Databases — Programming Project

**University of Illinois Chicago | Fall 2026**  
**Instructor:** A. Asudeh  
**Course Website:** https://asudeh.github.io/teaching/archive/cs594fall26

# Pathology Image RAG

A multimodal Retrieval-Augmented Generation system for pathology visual question answering using **PathVQA**, **PLIP embeddings**, a **custom NumPy VectorDB**, **QA-level semantic retrieval**, and **Llama 3.1**.

The project investigates whether pathology image information, vector similarity search, and retrieved textual evidence can be combined to generate useful answers about pathology images.

The final system combines visual and semantic retrieval using adaptive score-level fusion, retrieves compact QA evidence, generates grounded answers, and abstains when retrieval confidence is low.

---

## Team Member and Contributions

### Jaaswand Kutre

- Designed and implemented the end-to-end pathology RAG pipeline
- Processed PathVQA and created image, description, and QA indexes
- Implemented PLIP image/text embeddings and a custom NumPy VectorDB
- Implemented image-only, vector-fusion, score-fusion, and QA-level retrieval
- Implemented adaptive fusion and confidence-based abstention
- Integrated Llama 3.1 through Ollama
- Built the evaluation framework and Streamlit application
- Conducted validation, ablation studies, and held-out test evaluation

---

# Project Objective

Pathology Visual Question Answering requires reasoning over both:

- visual information from a pathology image
- semantic information from the accompanying question

Visual similarity alone can be misleading because visually similar pathology images may represent different organs, diseases, or findings.

The goal is to build a RAG system that:

- retrieves relevant pathology examples
- combines visual and question relevance
- selects compact supporting evidence
- generates grounded answers
- estimates retrieval confidence
- abstains when evidence is unreliable

---

# Dataset: PathVQA

The project uses the recommended **PathVQA** dataset:

https://huggingface.co/datasets/flaviagiammarino/path-vqa

PathVQA contains pathology-related images paired with natural-language questions and answers. It includes histology slides, gross specimens, diagrams, illustrations, and other pathology imagery.

The final training index contains:

```text
2,599 training images
17,995 QA chunks
```

Each indexed image stores its image ID, path, description, QA pairs, and dataset split.

---

# System Architecture

The final architecture is:

```text
                          ┌───────────────────┐
                          │   Query Image     │
                          └─────────┬─────────┘
                                    │
                                    ▼
                             PLIP Image Encoder
                                    │
                                    ▼
                              Visual Scores
                                    │
                                    │
┌───────────────────┐               │
│     Question      │               │
└─────────┬─────────┘               │
          │                         │
          ▼                         │
   Question-Type Detector           │
          │                         │
    ┌─────┴─────┐                   │
    │           │                   │
 Yes/No       Open-ended            │
 α = 0.3       α = 0.8              │
    │           │                   │
    └─────┬─────┘                   │
          │                         │
          ▼                         │
    PLIP Text Encoder               │
          │                         │
          ▼                         │
 QA Semantic Similarity             │
          │                         │
          └─────────────┬───────────┘
                        ▼
                 Score-Level Fusion
                        │
                        ▼
               Top-1 Retrieved Image
                        │
                        ▼
                Top-2 QA Evidence
                        │
                        ▼
                    Llama 3.1
                        │
                        ▼
               Candidate RAG Answer
                        │
                        ▼
                 Confidence Gate
                        │
                 ┌──────┴──────┐
                 │             │
            Confidence      Confidence
             ≥ 0.396         < 0.396
                 │             │
                 ▼             ▼
              ANSWER        ABSTAIN
```

Final configuration:

```text
Yes/No α          = 0.3
Open-ended α      = 0.8
Top-K images      = 1
QA evidence       = 2
Candidate pool    = 30
Gate threshold    = 0.396
```

---

# PLIP Embeddings

The project uses the recommended PLIP model:

https://github.com/pathologyfoundation/plip

Model:

```text
vinid/plip
```

PLIP produces **512-dimensional embeddings** for images and text.

```text
Image → PLIP Image Encoder → 512-D vector
Text  → PLIP Text Encoder  → 512-D vector
```

Vectors are L2-normalized, allowing cosine similarity to be computed as:

```python
similarity = database_vectors @ query_vector
```

---

# Custom NumPy VectorDB

A lightweight vector database was implemented directly using NumPy.

It supports:

- vector and metadata storage
- batch insertion
- exact cosine-similarity search
- save/load using pickle

Three indexes are generated locally:

```text
db/image_db.pkl
db/text_db.pkl
db/qa_db.pkl
```

### Image DB
Stores image embeddings for visual retrieval.

### Text DB
Stores full-description embeddings used in earlier experiments.

### QA DB
Stores an independent embedding for every QA pair, enabling fine-grained semantic retrieval.

The generated `.pkl` indexes are not committed to GitHub because they can be rebuilt from the dataset.

---

# Visual and Semantic Retrieval

For a query image:

```text
visual_score =
cosine(query_image_embedding, stored_image_embedding)
```

For a question:

```text
semantic_score =
cosine(question_embedding, stored_QA_embedding)
```

For each training image, the strongest associated QA match becomes its semantic relevance score.

This separates visual similarity from question-specific semantic relevance.

---

# Adaptive Score-Level Fusion

Early experiments directly combined image and question embeddings, but this did not consistently improve retrieval.

The final system instead combines independently computed visual and semantic scores:

```text
combined_score =
α × normalized_visual_score
+
(1 - α) × normalized_semantic_score
```

The fusion weight depends on question type:

```text
Yes/No:
α = 0.3
30% visual + 70% semantic

Open-ended:
α = 0.8
80% visual + 20% semantic
```

Question type is inferred only from the question text. Gold answers are never used for routing.

---

# QA-Level Evidence

Earlier versions used one long description for each image. This introduced unrelated information and could be truncated by the PLIP text encoder.

The final system indexes each QA pair independently.

After selecting the Top-1 image, the system retrieves the **two most semantically relevant QA chunks** associated with that image.

Only those compact evidence chunks are sent to the generator.

---

# RAG with Llama 3.1

Generation uses **Llama 3.1** through Ollama.

The LLM does not directly receive the pathology image.

```text
Image
  ↓
PLIP Retrieval
  ↓
Relevant QA Evidence
  ↓
Llama 3.1
```

The generator receives the question and retrieved QA evidence and is instructed to:

- answer using retrieved evidence
- return exactly `yes` or `no` for binary questions
- provide short open-ended answers
- return `unsure` when evidence is insufficient

A no-retrieval baseline is also included where Llama receives only the question.

---

# Confidence and Abstention

Visual similarity alone was not reliable because incorrect retrievals could still receive high similarity scores.

The final confidence mechanism uses:

```text
Visual similarity
Semantic similarity
Combined retrieval score
Top-1 / Top-2 ranking margin
```

Each signal is converted into a percentile using **validation-set distributions only**.

### Yes/No Confidence

```text
confidence =
(
semantic_percentile
+ combined_percentile
+ margin_percentile
) / 3
```

### Open-Ended Confidence

```text
confidence =
(
visual_percentile
+ combined_percentile
+ margin_percentile
) / 3
```

Final decision:

```text
confidence >= 0.396 → ANSWER
confidence < 0.396  → ABSTAIN
```

The confidence score is a ranking signal, not a calibrated probability of correctness.

---

# Repository Structure

```text
pathology-rag/
├── app/
│   └── demo.py
├── data/
│   └── ...
├── db/
│   └── generated locally
├── results/
│   ├── final_test_summary.csv
│   ├── final_test_per_question.csv
│   └── v5_gate_per_question.csv
├── src/
│   ├── baseline.py
│   ├── build_descriptions.py
│   ├── build_index.py
│   ├── config.py
│   ├── embedder.py
│   ├── evaluate_final.py
│   ├── llm.py
│   ├── load_data.py
│   ├── rag.py
│   ├── retrieve_v5.py
│   └── vector_db.py
├── AI_USAGE.md
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Installation

Clone the repository:

```bash
git clone <COURSE_REPOSITORY_URL>
cd pathology-rag
```

Create and activate the environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Llama 3.1 using Ollama:

```bash
ollama pull llama3.1
```

Start Ollama if required:

```bash
ollama serve
```

---

# Build the Project

Prepare PathVQA:

```bash
python src/load_data.py
```

Build the description banks:

```bash
python src/build_descriptions.py
```

Build the vector indexes:

```bash
python src/build_index.py
```

This generates:

```text
db/image_db.pkl
db/text_db.pkl
db/qa_db.pkl
```

---

# Run the Application

```bash
streamlit run app/demo.py
```

The application supports:

- random PathVQA test examples
- custom image uploads
- automatic question-type detection
- adaptive score-level fusion
- retrieved evidence visualization
- RAG vs. baseline comparison
- retrieval confidence inspection
- answer/abstain decisions

---

# Evaluation Methodology

Architecture choices were tuned using the **validation split only**.

Experiments evaluated:

- image-only retrieval
- vector-level fusion
- description score fusion
- QA-level retrieval
- fusion weight α
- adaptive α
- Top-K
- number of evidence chunks
- confidence signals
- abstention threshold

After selecting the final configuration, all parameters were frozen before held-out testing.

Final test evaluation:

```text
100 questions
Random seed = 0
```

Metrics include:

- Exact Match
- Token F1
- Contains
- Yes/No Accuracy
- Open-Ended Exact Match
- Retrieval/Evidence Hit
- Coverage

---

# Validation Results

| System | F1 |
|---|---:|
| B0: LLM only | 0.091 |
| B1: Image-only RAG | 0.317 |
| V1: Vector-level fusion | 0.315 |
| V2: Description score fusion | 0.383 |
| V3b: QA-chunk fusion | 0.407 |
| V4: Adaptive fusion, K=3 | 0.464 |
| **V4: Adaptive fusion, K=1** | **0.507** |
| **V5: Gated, ~70% coverage** | **0.596** |

K experiment:

| K | F1 |
|---:|---:|
| **1** | **0.507** |
| 3 | 0.464 |
| 5 | 0.442 |

Increasing K improved retrieval coverage but introduced additional context noise.

---

# Final Held-Out Test Results

| System | Coverage | EM | F1 | Contains | Yes/No Acc. | Open-Ended EM |
|---|---:|---:|---:|---:|---:|---:|
| V4 Adaptive RAG | 1.00 | 0.300 | 0.324 | 0.320 | 0.386 | 0.232 |
| **V5 Confidence-Gated RAG** | **0.71** | **0.394** | **0.420** | **0.423** | **0.486** | **0.306** |

The confidence gate abstained on:

```text
29 / 100 questions
```

At 71% coverage:

```text
F1: 0.324 → 0.420
EM: 0.300 → 0.394
```

Gated results should always be interpreted together with coverage.

---

# What Worked

### QA-Level Retrieval
More precise and less noisy than long image descriptions.

### Score-Level Fusion
Combining independent visual and semantic scores worked better than directly combining embeddings.

### Adaptive Fusion
Yes/No questions benefited from greater semantic weighting, while open-ended questions benefited from greater visual weighting.

### K = 1
A smaller retrieval context produced better final generation quality than K=3 or K=5.

### Multi-Signal Confidence
Using multiple retrieval signals was more reliable than visual similarity alone.

### Abstention
The system could reject weak retrievals instead of confidently returning unsupported answers.

---

# What Did Not Work

### Image-Only Retrieval
High visual similarity did not guarantee semantic relevance.

### Vector-Level Fusion
Validation F1 was `0.315`, compared with `0.317` for image-only retrieval.

### Long Image Descriptions
They introduced unrelated facts and could be truncated by the PLIP text encoder.

### Visual-Only Confidence
Incorrect candidates could still have high visual similarity.

### Larger K
More retrieved evidence increased recall but introduced noise and reduced answer quality.

---

# Limitations

- PathVQA contains heterogeneous image types including histology, gross pathology, diagrams, and illustrations.
- PLIP image and text similarities have different score distributions.
- The final held-out evaluation contains only 100 questions.
- There is a validation/test generalization gap (`0.507` validation F1 vs. `0.324` ungated test F1).
- Question-type detection uses a simple rule-based approach.
- The NumPy VectorDB performs exact search and would not scale efficiently to millions of vectors.
- The LLM does not directly inspect the query image and depends on successful retrieval.
- The confidence score is not a calibrated probability of correctness.

---

# AI Usage Disclosure

AI usage for this project is documented separately in:

[`AI_USAGE.md`](AI_USAGE.md)

The disclosure describes the tools used, tasks for which assistance was requested, affected code/documentation, and how suggestions were reviewed and verified.

---

# Video Demo

The recorded demonstration includes:

- project objective and architecture
- PathVQA dataset
- PLIP embeddings
- custom NumPy VectorDB
- adaptive multimodal retrieval
- QA-level evidence
- RAG vs. baseline
- confidence and abstention
- evaluation results
- limitations
- working Streamlit application

**Video Demo:**  
[Watch the project demo](https://youtu.be/dE6iRl17y6o)

---

# Quick Run

```bash
source .venv/bin/activate

python src/load_data.py
python src/build_descriptions.py
python src/build_index.py

ollama pull llama3.1

python src/evaluate_final.py

streamlit run app/demo.py
```