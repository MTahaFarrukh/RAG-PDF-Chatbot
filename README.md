# The Reading Room — Chat with your PDFs

A Streamlit front end for your RAG pipeline: upload PDFs, they get chunked,
embedded (HuggingFace `all-mpnet-base-v2`), stored in an in-memory Chroma
vectorstore, retrieved with MMR, and answered by Mistral.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file next to `app.py` (optional — you can also paste the key
into the sidebar at runtime):

```
MISTRAL_API_KEY=your_key_here
```

## Run

```bash
streamlit run app.py
```

## Using it

1. Open the app — if no `MISTRAL_API_KEY` is set, paste one into the sidebar.
2. Drag one or more PDFs into "Accession into archive" and click the button.
   The sidebar's "Card Catalog" will list each file with its page/chunk counts.
3. Ask questions in the chat box. Answers are grounded only in the PDFs you've
   uploaded, and each reply is tagged with which source document(s) it drew from.
4. "Clear archive" wipes the vectorstore and chat history to start fresh.

## Project files

- `app.py` — the Streamlit UI (upload PDFs, chat with them). This is the
  recommended way to use the project; it already contains the ingestion and
  retrieval logic from the two scripts below, combined.
- `create_database.py` — original standalone script that builds a persisted
  Chroma store on disk (`chroma-db/`) from a single hardcoded PDF path.
- `main.py` — original standalone CLI chat loop that queries that persisted
  store.

You don't need to run `create_database.py` / `main.py` to use `app.py` — they're
kept here as the original CLI version of the pipeline.

## Notes

- The vectorstore is in-memory and per-session (it resets when the Streamlit
  process restarts) rather than persisted to `chroma-db/`, so re-running the
  app starts with an empty archive — upload again to rebuild it.
- Chunk size/overlap are adjustable under "Chunking settings" before you
  accession a document.
