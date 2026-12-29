# Literature RAG

Select a paper by author and year, ask a question, and trace the answer back to specific passages in that paper.

**Work in progress** · Python 3.12 · PostgreSQL 17 · pgvector · PyMuPDF · OpenAI API

## Example

Magali Paquot (2019). [*The phraseological dimension in interlanguage complexity research*](https://doi.org/10.1177/0267658317694221).

**How many texts were used in this study?**

> The study used **98 learner texts**—research papers written by French EFL learners. `[Section: Data | Chunks: 1119]`

This answer came from a local run of `paper_search.py`. The [paper’s Data section](https://www.researchgate.net/publication/313108680_The_phraseological_dimension_in_interlanguage_complexity_research) confirms the count. Chunk IDs are local to each database.

## How it works

| Script | Purpose |
| --- | --- |
| [`01_check_pdf_paths.py`](01_check_pdf_paths.py) | Flag missing PDFs registered in PostgreSQL. |
| [`02_pdf_to_sections_chunks.py`](02_pdf_to_sections_chunks.py) | Split PDFs into sections and overlapping chunks. Skip unchanged files and preserve the last successful parse if a replacement fails. |
| [`03_generate_embeddings.py`](03_generate_embeddings.py) | Generate missing embeddings in batches and store them in pgvector. |
| [`04_paper_rag.py`](04_paper_rag.py) | Rerank passages from the selected paper, add nearby context and generate an answer with section and chunk citations. |

<details>
<summary><strong>Database schema</strong> · 6 tables and 8 foreign keys</summary>

`paper_authors` links authors to papers. Each chunk can point back to its paper, PDF and section.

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

</details>

## Quick start

In a Python 3.12 virtual environment, run these commands from the repository root. The parser tests need no database or API key.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_incremental_parser.py" -v
```

<details>
<summary><strong>Try the demo</strong> · Use a generated PDF without downloading the paper above</summary>

Copy [.env.example](.env.example) to `.env`. Follow [steps 1 and 2 of the test guide](INCREMENTAL_TEST_GUIDE.md#1-set-up-the-test-database) to set up `literature_rag_dev` and parse the sample PDF twice. Expect `processed` on the first run and `skipped` on the second.

To try question answering, link a fictional author to the sample paper. Run this SQL in pgAdmin on `literature_rag_dev`.

```sql
WITH demo AS (
    SELECT p.paper_id
    FROM public.papers AS p
    WHERE p.paper_key = '__incremental_demo_v1__'
      AND NOT EXISTS (
          SELECT 1 FROM public.paper_authors AS pa
          WHERE pa.paper_id = p.paper_id
      )
), new_author AS (
    INSERT INTO public.authors (full_name, family_name)
    SELECT 'Alex Demo', 'Demo' FROM demo
    RETURNING author_id
)
INSERT INTO public.paper_authors (paper_id, author_id, author_order)
SELECT demo.paper_id, new_author.author_id, 1
FROM demo CROSS JOIN new_author;
```

In `.env`, set `OPENAI_API_KEY`, `EMBEDDING_MODEL=text-embedding-3-small` and a `GENERATION_MODEL` compatible with the Responses API and the [reasoning setting](config.py). The following commands send text to OpenAI and may incur charges. Replace `1` with the sample document ID.

```bash
python 03_generate_embeddings.py --document-id 1
python 04_paper_rag.py
```

Enter `Demo` and `2026`, then ask *What should happen if the same PDF is processed again without any changes?* The answer should cite **Results** and say to skip the unchanged PDF.

</details>

## Roadmap

- Verify the sample answer and citation with a live model.
- Automate parser, embedding and database rollback tests.
