# ResearchLens v2 — Adaptive Research Paper Intelligence System

ResearchLens ingests a raw research paper — via arXiv search or direct PDF upload — and produces structured summaries, semantic keyword extraction, and grounded natural language answers to questions about the paper's content. The system is technically non-trivial primarily because it treats different paper types differently: a custom STEM classification scorer determines whether a paper is equation-heavy before parsing begins, and all downstream cleaning, NLP analysis, and rendering branch on that classification. A paper on transformer attention mechanisms and a paper on graph topology get processed through different pipelines without any manual labeling of either.

---

## Technical Contributions

What was built from scratch vs. what was configured or connected:

**STEM classification scoring system** — A three-tier signal detector (weak/medium/strong) with per-category frequency thresholds and score caps, applied to sampled page ranges that exclude the reference section to avoid false positives from citation numbers. Threshold of 30 was calibrated empirically on test papers. The classifier branches all downstream processing: equation-heavy papers get a dedicated equation protection layer and an equations tab in the UI; text-heavy papers skip it.

**Dual-version text cleaning pipeline** — Two distinct cleaning passes per section: a preserved version that keeps capitalization and punctuation for SpaCy NER/POS, and a processed version that strips equations, lowercases, and removes stopwords for TF-IDF. References are cleaned but never processed to avoid corrupting citation text.

**Equation protection layer** — Regex patterns tag math regions with `[EQ]...[/EQ]` markers before any cleaning or NLP. All downstream functions check for these markers before processing. This prevents Greek letters, operator symbols, and LaTeX commands from being stripped or mis-tokenized.

**Section segmentation** — Regex-based header matching handles real-world PDF edge cases: merged headers (e.g., `"ExperimentalEvaluation"`), split headers across lines (number on one line, title on the next), and variant naming conventions across venues.

**Hybrid keyword extraction** — Three sources per section: TF-IDF top terms (statistical), SpaCy noun phrases (syntactic, requiring 2+ consecutive noun/adjective tokens appearing ≥2 times), and KeyBERT keyphrases (semantic). These are merged and deduplicated per section.

**Custom NER layer** — Regex patterns for ML model names (BERT, GPT, T5, ResNet, CLIP variants) and benchmark dataset names (ImageNet, SQuAD, GLUE, CoNLL, etc.) that SpaCy's general-purpose model does not reliably detect.

**Section importance weighting** — Manually designed weights (abstract: 1.0, conclusion: 0.95, methodology: 0.85, results: 0.85, experiments: 0.80, introduction: 0.70, related work: 0.40, references: 0.0) used to prioritize content during keyword extraction and summarization.

**RAG prompt construction** — Context assembly from top-k FAISS-retrieved chunks, formatted as an instruction-following message for Llama with two modes: `qa` (direct factual answers) and `explain` (detailed explanations).

---

## Repository Structure

```
Research lense/
├── ResearchAssistant_ArXiv_Paper_Fetcher.ipynb   — Module 1: arXiv search, PDF download, metadata
├── ResearchLens_v2_App.ipynb                     — Modules 2-5: parsing, NLP, RAG, Streamlit app
└── README.md
```

Intermediate outputs (PDFs, metadata JSON, processed chunks) are saved to Google Drive for session persistence.

---

## Quickstart

```python
# 1. Mount Drive and create folder structure
drive.mount('/content/drive')

# 2. Install all dependencies (first cell of ResearchLens_v2_App.ipynb)
!pip install arxiv pymupdf pdfplumber streamlit sentence-transformers faiss-cpu
!pip install keybert spacy wordninja transformers accelerate bitsandbytes pyngrok

# 3. Set HuggingFace token (required for Llama-3.2-3B-Instruct)
from huggingface_hub import login
login(token="hf_...")

# 4. Run all cells — final cell launches the Streamlit app via pyngrok
```

To fetch papers from arXiv, run `ResearchAssistant_ArXiv_Paper_Fetcher.ipynb` first.

---

## Requirements

| Component | Details |
|-----------|---------|
| Language | Python 3.x |
| PDF parsing | PyMuPDF (fitz), pdfplumber |
| NLP | SpaCy (en_core_web_sm), KeyBERT, NLTK |
| Embeddings | sentence-transformers |
| Vector search | FAISS |
| LLM | Llama-3.2-3B-Instruct (HuggingFace, gated) |
| UI | Streamlit + pyngrok |
| Paper retrieval | arxiv Python client |
| Environment | Google Colab + Google Drive |

---

## Stack

| Component | Tool |
|-----------|------|
| Paper ingestion | arxiv client + PyMuPDF |
| STEM classification | Custom scoring system (built from scratch) |
| Text cleaning | Custom dual-pass pipeline |
| Keyword extraction | TF-IDF + SpaCy + KeyBERT (merged) |
| Named entity recognition | SpaCy + custom regex NER |
| Embedding | sentence-transformers |
| Vector search | FAISS |
| LLM QA | Llama-3.2-3B-Instruct |
| UI | Streamlit |

---

## Limitations

The STEM classifier uses heuristic signal detection calibrated on a small test set — it may misclassify papers with heavy pseudocode or algorithm boxes as equation-heavy. Section segmentation relies on regex and will miss headers that use non-standard formatting or are embedded mid-paragraph. The 3B Llama model is sufficient for direct factual extraction but degrades on multi-hop reasoning or synthesis across sections. Drive-based persistence requires session re-mounting and cannot be shared across accounts.
