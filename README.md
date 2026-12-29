# Literature RAG

A Python and PostgreSQL pipeline for asking questions about a specific academic paper. Select a paper by author and year, ask a question, and trace the answer back to the sections and text chunks used as evidence.

> **Project status — Work in progress.** The local pipeline supports PDF parsing, embedding generation and question answering. The included demo covers ingestion and embeddings. A reproducible question-answering example and automated checks across the full pipeline are still on the roadmap.

## Tech stack

Python 3.12 and PyMuPDF handle extraction and chunking. Psycopg connects to PostgreSQL 17, where pgvector stores and searches embeddings. The OpenAI API generates embeddings and answers.

## How it works

| Stage | Script | What it does |
| --- | --- | --- |
| Check PDF paths | [`01_check_pdf_paths.py`](01_check_pdf_paths.py) | Reports missing PDF files using the paths registered in PostgreSQL. |
| Parse PDFs | [`02_pdf_to_sections_chunks.py`](02_pdf_to_sections_chunks.py) | Extracts text, identifies sections and saves overlapping chunks. Skips unchanged documents after a successful parse. |
| Generate embeddings | [`03_generate_embeddings.py`](03_generate_embeddings.py) | Generates missing vectors in batches, checks their dimensions and stores them in PostgreSQL with pgvector. |
| Ask a question | [`04_paper_rag.py`](04_paper_rag.py) | Retrieves and reranks passages from the selected paper, adds nearby text and asks the model to cite sections and chunk IDs. |

## Database schema

A paper can have several authors, and an author can write several papers. The `paper_authors` table records each pair once and stores the order in which the authors appear on the paper.

Each retrieved passage comes from `chunks`. Its `paper_id` ties it to the selected paper, `document_id` identifies the source PDF, and `section_id` points to the section when available.

The diagram shows selected columns and all eight foreign key relationships. **PK** marks a primary key, **FK** a foreign key, and **UK** a unique key.

```mermaid
erDiagram
    authors ||--o{ paper_authors : "receives credit"
    papers ||--o{ paper_authors : "lists authors"
    papers |o..o{ documents : "has files"
    papers |o..o{ sections : "has sections"
    papers |o..o{ chunks : "has passages"
    documents |o..o{ chunks : "provides text"
    sections |o..o{ chunks : "groups"
    sections }o..o| documents : "extracted from"

    authors {
        integer author_id PK
        text full_name
        text family_name
    }
    paper_authors {
        integer paper_id PK, FK
        integer author_id PK, FK
        integer author_order
    }
    papers {
        integer paper_id PK
        text paper_key UK
        text title
        integer publication_year
        text doi
    }
    documents {
        integer document_id PK
        integer paper_id FK
        text file_path
        text parse_status
        text parsed_file_sha256
        text parse_pipeline_version
    }
    sections {
        integer section_id PK
        integer paper_id FK
        integer document_id FK
        text section_title
        integer section_order
    }
    chunks {
        integer chunk_id PK
        integer paper_id FK
        integer document_id FK
        integer section_id FK
        integer chunk_order
        text chunk_text
        vector(1536) embedding
    }
```

## What happens when a paper changes?

The parser tracks each PDF by its contents and the rules used to process it. This lets a researcher rerun the pipeline after replacing a file, even when the filename stays the same.

| Scenario | Pipeline behavior |
| --- | --- |
| The same PDF is processed twice | The second run skips parsing if the previous run succeeded, the file fingerprint and parser version match, and sections and chunks still exist. |
| A revised PDF replaces the original | The parser rebuilds that document’s sections and chunks in one transaction. Run the embedding step again to index the new chunks. |
| The replacement PDF is unreadable | The parser records the failure and keeps the previous successful chunks and fingerprint. |
| An embedding job stops between batches | Completed batches remain in PostgreSQL. The next run picks up valid chunks that still need vectors. |

## Project structure

The four scripts above run from the repository root. They share [config.py](config.py) for settings and [database.py](database.py) for PostgreSQL connections.

| Directory | Contents |
| --- | --- |
| [`migrations/`](migrations/) | SQL scripts for the initial schema and document processing metadata. |
| [`tests/`](tests/) | Offline regression tests for incremental parsing and error handling. |
| [`tools/`](tools/) | A utility that generates and registers a sample PDF for the ingestion demo. |

## Install dependencies and run the parser tests

Activate a Python 3.12 virtual environment. From the repository root, install the versions listed in [requirements.txt](requirements.txt) and run the 20 [parser tests](tests/test_incremental_parser.py). These tests use generated PDFs and a simulated database connection, so you can run them without PostgreSQL or an API key.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_incremental_parser.py" -v
```

## Run the sample ingestion pipeline

The demo generates its own two-page PDF. You can try parsing and repeat runs with a local database. Generating embeddings in step 3 also requires an OpenAI API key.

### 1. Set up a development database

Use PostgreSQL 17 with the pgvector extension available on the server. Create an empty database named `literature_rag_dev`. In pgAdmin, open the Query Tool for that database and run these scripts once, in order.

1. [001_initial_schema.sql](migrations/001_initial_schema.sql) creates the tables and enables the vector extension.
2. [002_add_document_processing_metadata.sql](migrations/002_add_document_processing_metadata.sql) adds parser status, file fingerprints, timestamps and error details.

Copy [.env.example](.env.example) to `.env` in the repository root. Set `DB_NAME=literature_rag_dev` and fill in `DB_HOST`, `DB_PORT`, `DB_USER` and `DB_PASSWORD`. Keep credentials local.

### 2. Parse a sample paper twice

```bash
python tools/prepare_incremental_demo.py
```

The [demo helper](tools/prepare_incremental_demo.py) creates a two-page PDF and prints its document ID. Replace `1` below with that ID. Run the parser twice without changing the PDF.

```bash
python 02_pdf_to_sections_chunks.py --document-id 1
python 02_pdf_to_sections_chunks.py --document-id 1
```

For a new document, expect `result=processed` followed by `result=skipped`. The [incremental test guide](INCREMENTAL_TEST_GUIDE.md) also walks through a revised PDF, a broken file and recovery.

### 3. Generate embeddings

Set `OPENAI_API_KEY` and replace the `EMBEDDING_MODEL` placeholder in `.env` with a model that supports 1,536 dimensions, such as `text-embedding-3-small`. This step sends chunk text to the API.

```bash
python 03_generate_embeddings.py --document-id 1
```

In a local run, the sample produced four chunks. The first embedding run saved four vectors. Running the same command again reported `No valid chunks require embeddings.`

Omit `--document-id` to process all registered documents in the parser or all eligible pending chunks in the embedding job.

## Ask a question about a registered paper

The demo creates paper and document records only. The question-answering script also needs an author linked to the paper through `paper_authors`. Use a paper with that link and searchable chunks. Set `GENERATION_MODEL` in `.env` to a model available to your account that supports the Responses API and the reasoning setting in [config.py](config.py).

```bash
python 04_paper_rag.py
```

Enter the author’s surname and publication year, select the paper if several match, then ask a question such as *How did the authors select their participants?* The terminal shows the chunk IDs supplied to the model so you can check the answer against the source text.

## Roadmap

- [ ] Link the demo paper to a sample author and verify retrieval against a known passage.
- [ ] Run parser tests on GitHub Actions and add tests for single-document embedding jobs.
- [ ] Verify rollback after a failed chunk insert against a real PostgreSQL database.
- [ ] Reproduce the full workflow in a clean environment.
