# ResearchGPT 🔬

A local-first AI research assistant for PDF papers, powered by Ollama.
No paid APIs. No data leaves your machine.

## Features
- 📋 Structured paper summaries
- 💬 Citation-aware RAG chat
- 🎓 Tutor agent (Beginner / Expert mode)
- 🎤 Viva question generator (Basic → Advanced)
- 🃏 Flashcard generator with CSV export
- 🔍 Research gap detector
- 📚 Multi-paper literature review

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start Ollama and pull the default model
ollama serve &
ollama pull gemma3:4b            # or gemma2:2b for low-memory machines

# 4. Launch the app
streamlit run app.py
```

## Folder Structure
```
researchgpt/
├── app.py                  ← Streamlit UI
├── config.py               ← All settings (env-var driven)
├── requirements.txt
├── .env.example            ← Copy to .env to override defaults
├── modules/
│   ├── __init__.py
│   ├── ollama_client.py    ← Ollama SDK wrapper (fixed attribute access)
│   ├── pdf_processor.py    ← PyMuPDF extraction + text cleaning
│   ├── chunking.py         ← Overlapping character chunker
│   ├── embeddings.py       ← Sentence Transformer embedder
│   ├── vector_store.py     ← FAISS cosine-similarity store
│   ├── rag_engine.py       ← RAG orchestration + citation prompts
│   ├── summarizer.py       ← Summary agent
│   ├── tutor_agent.py      ← Tutor agent (Beginner/Expert personas)
│   ├── viva_agent.py       ← Viva question generator
│   ├── flashcards.py       ← Flashcard generator + CSV parser
│   ├── gap_detector.py     ← Research gap detector
│   └── literature_review.py← Multi-paper comparative review
├── data/                   ← (auto-created) uploaded PDFs
└── vectorstore/            ← (auto-created) persisted FAISS index
```

## Configuration
All settings can be set via environment variables or a `.env` file.
See `.env.example` for all options.

## Recommended Models (Ollama)
| Model | VRAM needed | Notes |
|---|---|---|
| `gemma3:4b` | ~5 GB | Best quality for this size |
| `gemma2:2b` | ~3 GB | Low-memory machines |
| `llama3.2:3b` | ~3 GB | Good alternative |
| `mistral:7b` | ~8 GB | Higher quality |

## Notes
- Scanned image-only PDFs require OCR before upload.
- Large PDFs (> 50 pages) may benefit from smaller chunk sizes.
- The FAISS index is saved to `vectorstore/` and survives restarts.
