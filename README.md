# Agentic Exam RAG (exex)

> A retrieval pipeline that turns noisy, fragmented exam-question PDFs into clean, individually
> retrievable questions using semantic chunking and an LLM-driven assembly agent.

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/RAG-LangChain-1c3c3c.svg)](https://python.langchain.com/)
[![Vector Store](https://img.shields.io/badge/vectorstore-Chroma-ff6f61.svg)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-research%20prototype-yellow.svg)](#status-and-limitations)

## The problem

Exam and question-bank PDFs are hostile to plain RAG. A single question is often split across
page boundaries (stem on one page, options on the next), and every question is buried under
metadata noise like `Question Id`, `Question Type`, `Correct Marks`, and repeated blocks. Naive
fixed-size chunking cuts questions in half and pollutes retrieval with junk.

This project handles that with two ideas that go beyond off-the-shelf splitting: a semantic
splitter that respects backward context, and an LLM assembly agent that stitches fragments back
into complete questions before they are ever embedded.

### Example input

The raw pages look like this: image-heavy question papers wrapped in exam-portal metadata.

![Example exam page](Main/Assets/StartingPage.png)

## What it does

1. **Load.** Recursively discovers PDFs and loads them page by page (`PyPDFLoader`).
2. **Semantic split.** `EmbeddingSplitter` embeds each line, finds semantic gaps via cosine
   similarity, and uses a backward lookback relationship graph so it will not cut between lines
   that are strongly tied to their recent context. Token, regex, and LLM splitters are also
   available.
3. **Assemble (agentic).** For each chunk, an LLM decides `prev` / `next` / `done` /
   `try_next_chunk_for_options` and keeps pulling neighboring chunks until the question is
   complete, then strips the metadata noise. This is the core differentiator.
4. **Embed.** A custom Hugging Face encoder (`bge-m3` by default) with mean-pooling and L2
   normalization, GPU-aware.
5. **Store.** Cleaned questions land in a Chroma vector store, each tagged with a `chunk_number`.
6. **Retrieve.** Finds the best semantic match, then expands to neighboring chunks by
   `chunk_number` and re-sorts by reading order (small-to-big context expansion).

## Architecture

```mermaid
flowchart TD
    A[Exam PDFs] --> B[Page loader]
    B --> C[Semantic splitter with lookback graph]
    C --> D{Assembly agent: prev / next / done}
    D -->|need more context| C
    D -->|complete question| E[Metadata cleaner]
    E --> F[Custom HF embeddings: bge-m3]
    F --> G[(Chroma vector store)]
    H[User query] --> I[Semantic search]
    G --> I
    I --> J[Neighbor-chunk expansion by chunk_number]
    J --> K[Ordered, cited results]
```

## Why this is interesting

- **Agentic ingestion, not just agentic chat.** The assembly loop is a bounded decision agent
  that reconstructs semantic units across arbitrary page breaks. Most RAG demos never touch the
  ingestion boundary problem.
- **Context-aware chunking.** Boundaries come from a cosine-gap signal combined with a backward
  relationship graph, not blind character counts.
- **Small-to-big retrieval.** Retrieval seeds on the strongest match and expands to its ordered
  neighbors to rebuild full question context.
- **Custom embeddings.** A thin, swappable encoder wrapper rather than a locked vendor endpoint.

## Tech stack

Python 3.11, LangChain, Chroma, Hugging Face Transformers, Sentence-Transformers, PyTorch,
Ollama (local llama3 for the assembly and cleaning steps).

## Project structure

```
exex/
  Main/
    Embeddings/       Custom Hugging Face embedding wrapper
    ProcessPdf/       PDF loading, splitting, assembly agent, prompts
    VectorStore/      Chroma store with neighbor-chunk retrieval
    ChatResponse/     LLM cleaning and response generation
    models.py         Pydantic data models
  Test/               Unit tests
  samples/            Sample exam PDF for a quick run
```

## Getting started

Prerequisites: Python 3.11, [Ollama](https://ollama.com) running locally, and a Hugging Face
account for gated tokenizers.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pull the local model used by the assembly and cleaning steps
ollama pull llama3:8b-instruct-q4_0

# 3. Authenticate with Hugging Face (needed for some tokenizers)
huggingface-cli login

# 4. Run the tests
python -m unittest discover -s Test -p "test_*.py" -v
```

On Windows PowerShell, run each command on its own line (PowerShell 5.1 does not support `&&`).

A sample paper is included at `samples/sample_exam.pdf` so you can exercise the loader and
splitter without supplying your own data.

## Status and limitations

This is a research prototype, and it is presented honestly as one.

- The assembly and cleaning steps depend on a local Ollama model, so quality tracks the local
  model you run.
- There is no OCR yet. Questions that exist only as images inside the PDF will not be extracted
  by the text loader.
- There is no single one-command pipeline entry point yet. The stages are composable but are
  wired together manually.
- Retrieval currently uses dense similarity plus neighbor expansion. Hybrid search and reranking
  are on the roadmap.

## Roadmap

- [ ] Single orchestrated ingest-to-query pipeline with a CLI entry point
- [ ] Provider-agnostic LLM layer (hosted plus local Ollama) with streaming
- [ ] FastAPI service exposing ingest and chat endpoints
- [ ] Hybrid retrieval (BM25 + dense) with cross-encoder reranking
- [ ] Evaluation harness (retrieval hit-rate, faithfulness, answer relevance)
- [ ] Web UI with a streaming chat view, source citations, and a live agent trace
- [ ] OCR fallback for image-only questions

## License

MIT. See [LICENSE](LICENSE).
