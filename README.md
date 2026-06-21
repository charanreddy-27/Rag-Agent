# 📄 PDF RAG Chatbot

A simple **Retrieval Augmented Generation (RAG)** chatbot that answers questions
**only** from your own PDF files.

It reads PDFs from a local folder, turns them into searchable embeddings stored
in a local FAISS database, retrieves the most relevant pieces for each question,
and asks **your company's LLM** to answer using just that context. If the answer
isn't in your documents, it replies:

> I could not find this information in the provided documents.

The interface is a clean, minimal Streamlit chat window — no login, no database,
no extra setup.

---

## 🧱 Tech stack

| Purpose            | Tool                                                   |
| ------------------ | ------------------------------------------------------ |
| Language           | Python                                                 |
| RAG framework      | LangChain                                              |
| PDF reading        | PyPDF                                                  |
| Embeddings         | Your company's API (OpenAI-compatible) via `langchain-openai` |
| Vector database    | FAISS (local, no server)                               |
| LLM                | Your company's API (OpenAI-compatible) via `langchain-openai` |
| UI                 | Streamlit                                              |

---

## 📁 Project structure

```
.
├── documents/          # put your PDF files here
│   └── README.txt
├── vector_store/       # FAISS index (created by ingest.py)
├── app.py              # Streamlit chat app
├── ingest.py           # builds the knowledge base from the PDFs
├── requirements.txt    # dependencies
├── .env.example        # template — copy to .env and fill in your values
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

### 1. (Recommended) Create a virtual environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Nothing is downloaded from HuggingFace — both embeddings and answers come from
> your company's API, so it works behind a corporate firewall.

### 3. Configure your company's API

Copy the template to `.env`, then fill in four values (this works with any
**OpenAI-compatible** endpoint — most internal company gateways and OpenAI itself):

```bash
# Windows:
copy .env.example .env
# macOS / Linux:
cp .env.example .env
```

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://llm.mycompany.com/v1   # your company's endpoint
LLM_MODEL=gpt-4o-mini                           # chat model they expose
EMBEDDING_MODEL=text-embedding-3-small          # embedding model they expose
```

> Ask your team which **chat** model and **embedding** model are available on the
> gateway, plus the base URL. Update `.env` — no code changes needed.

### 4. Add your PDFs

Drop one or more `.pdf` files into the `documents/` folder, for example:

```
documents/sample1.pdf
documents/sample2.pdf
```

---

## 🚀 Run

```bash
# 1. Build the knowledge base from the PDFs (run again whenever PDFs change)
python ingest.py

# 2. Start the chat app
streamlit run app.py
```

Streamlit will open a browser tab with the chat interface. Ask away!

---

## 🔍 How it works

1. **`ingest.py`** loads every PDF, splits the text into ~1000-character
   overlapping chunks, embeds each chunk via your company's embedding API, and
   saves a FAISS index to `vector_store/`.
2. **`app.py`** loads that index, and for each question:
   - retrieves the top relevant chunks,
   - passes them to your company's LLM with strict instructions to answer
     **only** from that context,
   - returns the fallback message when the answer isn't found.

---

## 🛠️ Customization

All settings live near the top of the scripts:

| Setting              | Where           | Default                                      |
| -------------------- | --------------- | -------------------------------------------- |
| Chunk size / overlap | `ingest.py`     | `1000` / `150`                               |
| Embedding model      | `.env`          | `EMBEDDING_MODEL` (e.g. `text-embedding-3-small`) |
| Chat model           | `.env`          | `LLM_MODEL` (e.g. `gpt-4o-mini`)             |
| API endpoint / key   | `.env`          | `OPENAI_BASE_URL` / `OPENAI_API_KEY`        |
| Chunks retrieved (k) | `app.py`        | `4`                                          |

> `ingest.py` and `app.py` both read `EMBEDDING_MODEL` from `.env`, so they
> always match. If you change it, re-run `python ingest.py` to rebuild the index.

### Using a different provider

The default `ChatOpenAI` client in `app.py` already covers any
**OpenAI-compatible** API. For other providers, change just the LLM in
`load_rag_chain()`:

**Azure OpenAI** — `pip install langchain-openai`, then:

```python
from langchain_openai import AzureChatOpenAI
llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT"),
    api_version=os.getenv("AZURE_API_VERSION"),      # e.g. 2024-06-01
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    temperature=0,
)
```

**Google Gemini** — `pip install langchain-google-genai`, then:

```python
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(
    model=os.getenv("LLM_MODEL", "gemini-1.5-flash"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)
```

---

## ❓ Troubleshooting

- **"Knowledge base not found"** → run `python ingest.py` first.
- **"OPENAI_API_KEY is not set"** → make sure you copied `.env.example` to `.env`
  and filled it in, then restart.
- **401 / authentication error** → wrong key. **404 / model not found** →
  wrong `LLM_MODEL` or `EMBEDDING_MODEL`. **connection error** → wrong
  `OPENAI_BASE_URL`.
- **Embeddings fail but chat works** → your gateway may use a different base URL
  or model name for embeddings. Confirm the embedding model name with your team.
- **"No PDF text was found"** → make sure real `.pdf` files are in `documents/`
  (scanned image-only PDFs have no extractable text).
