# Narrative Consistency Reasoning System
### Kharagpur Data Science Hackathon 2026 - Track A

This project implements an advanced AI pipeline to verify the consistency of hypothetical character backstories against full-length novels. It leverages **Pathway** for real-time vector retrieval and **Google Gemini (2.0 Flash)** for deep reasoning, ensuring that generated backstories do not contradict established narrative facts.

---

## 🚀 Key Features

*   **Multi-Stage Reasoning Pipeline**: logical flow from narrative parsing to final judgment.
*   **Pathway Vector Store**: Efficient, scalable RAG (Retrieval-Augmented Generation) for handling full novel texts.
*   **Chain-of-Thought (CoT) Decomposition**: Breaks down complex backstories into atomic, verifiable claims.
*   **Chain-of-Verification (CoVe) Judgment**: A rigorous judgment engine that explicitly checks timeline, causality, and trait consistency before ruling.
*   **Context-Aware Fact Extraction**: Distinguishes between explicit facts and character impressions.
*   **LLM-Based Constraint Canonicalization**: Merges redundant observations into concise character profiles.
*   **Dockerized Deployment**: Fully containerized environment for reproducible execution.

---

## 📂 Repository Structure

```
├── data/                   # Dataset files (train.csv, test.csv) and Novel .txt files
├── src/
│   ├── data_processing/    # Narrative segmentation and cleaning
│   ├── extraction/         # LLM-based fact extraction & constraint management
│   ├── retrieval/          # Pathway vector store & evidence retrieval assertions
│   ├── consistency/        # Judgment logic (Chain-of-Verification)
│   └── utils/              # Helper functions
├── scripts/                # Utility scripts (verification, model listing)
├── main.py                 # Main pipeline entry point
├── Dockerfile              # Docker image configuration
├── docker-compose.yaml     # Container orchestration
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## 🛠️ Prerequisites

*   **Docker** & **Docker Compose** (Recommended)
*   **Python 3.11+** (If running locally)
*   **Google Gemini API Key**: Required for LLM reasoning.

---

## ⚙️ Setup & Installation

### 1. Environment Configuration
Create a `.env` file in the root directory:
```bash
GEMINI_API_KEY=your_api_key_here
```

### 2. Running with Docker (Recommended)
The easiest way to run the pipeline is via Docker, which handles all dependencies including Pathway's specific requirements.

**Build and Run (Test Set):**
```bash
docker-compose up --build
```
This will automatically execute the pipeline on `data/test.csv` and generate `submission.csv`.

**Run on Train Set (for verification):**
```bash
docker-compose run narrative-consistency python -u main.py --train
```

### 3. Local Installation (Windows/Linux)
If you prefer running locally:
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Run pipeline
python main.py --test
```

---

## 🧠 Methodology: 4-Stage Pipeline

### Stage 1: Narrative Parsing & Constraint Extraction
*   **Goal**: Convert unstructured novel text into a structured "Character Constraint Graph".
*   **Process**:
    *   Segments novel into chunks (Chapters/Scenes).
    *   Extracts Traits, Beliefs, Motivations, Events, and World Rules using a **Context-Aware Prompt**.
    *   Canonicalizes these facts into a unified profile using **LLM Clustering**.

### Stage 2: Backstory Decomposition
*   **Goal**: Break complex user backstories into atomic units.
*   **Process**:
    *   Uses **Chain-of-Thought** prompting to analyze temporal order and causal links.
    *   Decomposes paragraphs into single, independent claims (e.g., "Born in 1815" vs "Born in Paris").

### Stage 3: Evidence Retrieval (Pathway)
*   **Goal**: Find relevant text passages for each claim.
*   **Process**:
    *   Ingests narrative segments into a **Pathway Vector Store**.
    *   Performs semantic search to retrieve the top-k most relevant segments.
    *   Reranks evidence using LLM to ensure true relevance.

### Stage 4: Consistency Judgment
*   **Goal**: Verify if the claim fits the narrative.
*   **Process**:
    *   The Judge accepts the Claim, Retrieved Evidence, and Character Constraints.
    *   Executes a **Chain of Verification**:
        1.  **Timeline Check**: Chronological contradictions?
        2.  **Causal Check**: Cause-and-effect logical?
        3.  **Fact Check**: Biographical accuracy?
    *   Outputs a binary valid/invalid prediction with a detailed rationale.

---

## 📊 Output

*   **submission.csv**: Contains the final predictions for the test set.
    *   Columns: `id`, `prediction` (0 or 1), `rationale`.

---

## 🐛 Troubleshooting

*   **Pathway Error on Windows**: If you encounter issues with Pathway on Windows, the code includes a robust local fallback using `sentence-transformers` and `scikit-learn`.
*   **Docker Output Buffering**: If logs aren't appearing, ensure you use `python -u` (unbuffered) in your commands. The Dockerfile is already configured for this.

---

### Author
Arnab Kumar Dey