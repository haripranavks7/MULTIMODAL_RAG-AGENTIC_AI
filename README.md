# MMRAG

## Project Overview

MMRAG is a local Multimodal Retrieval-Augmented Generation application. It ingests PDFs, images, audio files, and video files; extracts text from each modality; embeds the extracted text; stores it in a persistent local vector database; and answers user questions with source evidence.

The default workflow is assignment-compliant and local-first: if the local knowledge base does not contain enough relevant evidence, the agent clearly says that there is no sufficient information. An optional web fallback toggle is included only for demo scenarios where external fallback behavior needs to be shown.

## System Architecture Diagram

```mermaid
flowchart LR
    User["User"] --> UI["Streamlit UI"]
    UI --> Upload["File Upload"]
    Upload --> Router["Modality Router"]
    Router --> PDF["PDF Text Extraction"]
    Router --> OCR["Image OCR"]
    Router --> Audio["Audio Speech-to-Text"]
    Router --> Video["Video Audio Extraction"]
    Video --> Audio
    PDF --> Chunker["Text Chunking"]
    OCR --> Chunker
    Audio --> Chunker
    Chunker --> Embedder["SentenceTransformer Embeddings"]
    Embedder --> Chroma["Persistent ChromaDB Vector Store"]
    UI --> Agent["RAG Agent"]
    Agent --> Chroma
    Agent --> Ollama["Local Ollama LLM"]
    Agent --> Evidence["Answer with Evidence"]
    Evidence --> User
```

## Agent Workflow Diagram

```mermaid
flowchart TD
    Q["User submits query"] --> Search["Search local vector knowledge base"]
    Search --> Assess["Evaluate retrieval score and result count"]
    Assess --> Enough{"Sufficient local evidence?"}
    Enough -- Yes --> Prompt["Build grounded prompt from local context"]
    Prompt --> LLM["Generate answer with local LLM"]
    LLM --> LocalAnswer["Return answer, Knowledge Base origin, and evidence"]
    Enough -- No --> Fallback{"Web fallback enabled?"}
    Fallback -- No --> NoInfo["Return no sufficient information"]
    Fallback -- Yes --> Web["Search web snippets"]
    Web --> WebPrompt["Build grounded prompt from web results"]
    WebPrompt --> WebAnswer["Return fallback answer with web evidence"]
```

## Technologies Used

- Streamlit for the user interface
- pypdf for PDF text extraction
- Pillow and pytesseract for image OCR
- faster-whisper for local speech-to-text transcription
- moviepy and FFmpeg for video audio extraction
- sentence-transformers for local embeddings
- ChromaDB for persistent vector storage
- Ollama for local LLM answer generation
- duckduckgo-search for the optional web fallback demo

## Setup Instructions

Use Python 3.10 or newer.

Install system dependencies:

```bash
# macOS
brew install tesseract ffmpeg

# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y tesseract-ocr ffmpeg
```

Install Ollama and pull a local model:

```bash
ollama pull llama3.1
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional environment variables:

```bash
export OLLAMA_HOST=http://localhost:11434
export OLLAMA_MODEL=llama3.1
export RAG_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
export WHISPER_MODEL_SIZE=base
```

## Execution Steps

Start Ollama in one terminal:

```bash
ollama serve
```

Start the app in another terminal:

```bash
streamlit run app.py
```

Then open the local Streamlit URL, usually `http://localhost:8501`.

Basic usage:

1. Open the `Ingest` tab.
2. Upload PDFs, images, audio files, or video files.
3. Click `Ingest files`.
4. Open the `Ask` tab.
5. Enter a question and click `Run query`.
6. Review the answer, origin label, retrieval score, and evidence expanders.

## Demo Video Plan

Record a 3-5 minute demo with this flow:

1. System overview: show the Streamlit app, sidebar runtime settings, and knowledge base count.
2. Data ingestion: upload one PDF or image and one audio or video file, then click `Ingest files`.
3. Query execution: ask a question that is answerable from the uploaded content.
4. Evidence walkthrough: expand evidence panels and show source metadata such as page number or timestamp.
5. Insufficient information path: ask an unrelated question and show the local-only `No sufficient information` response.
6. Optional web fallback: enable `Allow web fallback`, ask the unrelated question again, and show the fallback origin and web evidence.

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── chroma/
│   └── uploads/
├── scripts/
│   └── check_syntax.py
└── src/
    ├── chunking.py
    ├── config.py
    ├── embeddings.py
    ├── extractors.py
    ├── llm.py
    ├── models.py
    ├── rag_agent.py
    ├── vector_store.py
    └── web_search.py
```

## Submission Checklist

- Push this project to a GitHub repository.
- Include the GitHub repository link in the submission.
- Record and upload the demo video.
- Include the demo video link in the submission.

## Notes

- The first run may download the embedding model and Whisper model.
- OCR requires the Tesseract system binary, not just the Python package.
- Video transcription requires FFmpeg.
- Scanned PDFs without selectable text are not OCRed as PDFs in this implementation; upload the scanned pages as images if OCR is needed.
- If Ollama is unavailable, the app still returns an extractive evidence summary, but the intended assignment path is to run a local Ollama model for LLM generation.
