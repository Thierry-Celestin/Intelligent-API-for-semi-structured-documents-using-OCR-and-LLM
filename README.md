# Insurance Document Q&A: OCR + RAG with FAISS and GPT-4

Upload a scanned or digital insurance PDF and ask questions about it in plain language. The system extracts the text with OCR, indexes it in a vector store and answers with a language model grounded in the retrieved passages.

![Python](https://img.shields.io/badge/Python-3.10-blue) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B) ![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED)

## Why this project

Insurance policies and leases are long, semi-structured documents. Finding a deductible, a renewal date or an exclusion means reading dozens of pages. This project shows a complete retrieval-augmented generation (RAG) pipeline, from raw PDF to an answer, exposed as an API and a web interface.

## How it works

```
PDF ─► OCR (Tesseract) ─► text cleaning ─► chunking (500 chars, 50 overlap)
                                                  │
                                    sentence-transformers embeddings
                                                  │
                                       FAISS index (L2 similarity)
                                                  │
question ─► embedding ─► top-3 chunks ─► prompt ─► GPT-4 (LangChain) ─► answer
```

| Stage | Implementation |
|---|---|
| OCR | `pdf2image` + `pytesseract` |
| Cleaning | whitespace and line-break normalisation (`preprocessing/clean_text.py`) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (500 characters, 50 overlap) |
| Embeddings | `sentence-transformers`, model `all-MiniLM-L6-v2` |
| Vector search | FAISS `IndexFlatL2`, top-3 retrieval |
| Generation | LangChain `ChatOpenAI` with `gpt-4`, prompt restricted to the retrieved context |
| Backend | FastAPI: `POST /upload/` and `POST /ask/` |
| Frontend | Streamlit |
| Packaging | Dockerfile, `docker-compose.yml`, Makefile |

## Project structure

```
.
├── api.py                  # FastAPI application
├── main.py                 # Indexing pipeline: OCR → clean → embed → FAISS
├── app/streamlit_app.py    # Streamlit interface
├── chatbot/chatbot.py      # Retrieval and answer generation
├── embeddings/             # Chunking and embeddings
├── ocr/                    # PDF to text
├── preprocessing/          # Text cleaning
├── vectorstore/            # FAISS index and chunks (generated)
├── data/                   # Sample policy and uploads
├── Dockerfile · docker-compose.yml · Makefile
└── requirements.txt
```

## Quick start

### With Docker

```bash
cp .env.example .env            # then add your OPENAI_API_KEY
docker compose up --build
```

- API: http://localhost:8000/docs
- Interface: http://localhost:8501

### Without Docker

```bash
sudo apt install tesseract-ocr poppler-utils
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then add your OPENAI_API_KEY

uvicorn api:app --port 8000 &
streamlit run app/streamlit_app.py
```

To index a document from the command line: `python main.py data/sample_insurance_policy.pdf`.

## API

```bash
# 1. Index a PDF
curl -F "file=@data/sample_insurance_policy.pdf" http://localhost:8000/upload/

# 2. Ask a question
curl -X POST http://localhost:8000/ask/ \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the deductible?"}'
```

## Limitations and next steps

- The index holds one document at a time: each upload replaces the previous one.
- Retrieval is purely semantic (dense vectors). A hybrid approach that adds keyword search, for example with ElasticSearch or OpenSearch, would help on exact terms such as clause numbers.
- There is no automatic evaluation yet. A set of question/answer pairs with retrieval and answer-quality metrics is the natural next step.
- Answers depend on OCR quality, so scanned documents with poor resolution degrade results.

## Author

Thierry Célestin Légué Doho: [GitHub](https://github.com/Thierry-Celestin)
