# Azure Setup Guide

## Prerequisites
- Azure subscription (free tier works for dev/testing)
- Python 3.11+

---

## Step 1 — Create an Azure AI Foundry Hub

1. Go to [ai.azure.com](https://ai.azure.com) and sign in.
2. Click **+ New hub**.
3. Fill in:
   - **Subscription**: your Azure subscription
   - **Resource group**: create new, e.g. `rg-rag-demo`
   - **Hub name**: e.g. `rag-demo-hub`
   - **Region**: choose one close to you (e.g. East US, West Europe)
4. Click **Next → Review + Create → Create**. Takes ~2 minutes.

---

## Step 2 — Create an AI Foundry Project

1. Inside your new hub, click **+ New project**.
2. **Project name**: e.g. `rag-demo`
3. Click **Create**.

---

## Step 3 — Deploy Models

Inside your project:

1. Go to **My assets → Models + endpoints → + Deploy model → Deploy base model**.

### Deploy GPT-4o (chat)
- Search for `gpt-4o` → Select → **Confirm**.
- **Deployment name**: `gpt-4o` (must match `CHAT_DEPLOYMENT` in `.env`)
- Leave defaults → **Deploy**.

### Deploy text-embedding-ada-002 (embeddings)
- Go back to **+ Deploy model → Deploy base model**.
- Search for `text-embedding-ada-002` → Select → **Confirm**.
- **Deployment name**: `text-embedding-ada-002` (must match `EMBEDDING_DEPLOYMENT` in `.env`)
- Leave defaults → **Deploy**.

---

## Step 4 — Get OpenAI Endpoint & Key

1. In your project, go to **Settings → Project settings**.
2. Under **Azure OpenAI**, copy:
   - **Target URI** → this is your `AZURE_OPENAI_ENDPOINT`
   - **Key** → this is your `AZURE_OPENAI_API_KEY`

> Alternatively: Azure Portal → your AI Hub resource → **Resource Management → Keys and Endpoint**.

---

## Step 5 — Create Azure AI Search

AI Foundry does **not** include a vector store — you provision it separately.

1. Go to [portal.azure.com](https://portal.azure.com).
2. Search for **"AI Search"** in the top bar → **+ Create**.
3. Fill in:
   - **Subscription**: same as above
   - **Resource group**: `rg-rag-demo` (same group)
   - **Service name**: e.g. `rag-demo-search` (globally unique)
   - **Region**: same region as your hub
   - **Pricing tier**: **Free** (for dev) or **Basic** (for production)
4. Click **Review + Create → Create**. Takes ~2 minutes.
5. Once deployed, go to the resource → **Settings → Keys**.
   - Copy **URL** → `AZURE_SEARCH_ENDPOINT`
   - Copy **Primary admin key** → `AZURE_SEARCH_KEY`

> The app automatically creates the search index on first upload — no manual index setup needed.

---

## Step 6 — Configure Environment

```bash
cd c:/ai-projects/rag-demo-azure
cp .env.example .env
```

Edit `.env` and fill in all values from Steps 4 and 5:

```env
AZURE_OPENAI_ENDPOINT=https://your-project.openai.azure.com/
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_API_VERSION=2024-08-01-preview
CHAT_DEPLOYMENT=gpt-4o
EMBEDDING_DEPLOYMENT=text-embedding-ada-002

AZURE_SEARCH_ENDPOINT=https://rag-demo-search.search.windows.net
AZURE_SEARCH_KEY=...
SEARCH_INDEX_NAME=rag-documents
```

---

## Step 7 — Install & Run

```bash
cd c:/ai-projects/rag-demo-azure

python -m venv .venv
source .venv/Scripts/activate      # Windows bash
# or: .venv\Scripts\activate.bat   # Windows cmd

pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## Usage

1. **Upload a PDF** — drag & drop or click the upload area in the sidebar.
   - The app parses the PDF, chunks it, embeds each chunk, and stores it in Azure AI Search.
2. **Ask a question** — type in the chat box and press Send (or Ctrl+Enter).
   - The app embeds your question, retrieves the top 5 most relevant chunks, and passes them as context to GPT-4o.
3. **Remove a document** — click the trash icon next to any document name.

---

## Cost Estimates (Free Tier)

| Resource | Free Tier Limit | Notes |
|---|---|---|
| Azure AI Search | 50 MB storage, 3 indexes | Sufficient for demos |
| Azure OpenAI | Pay-per-token (no free tier) | ~$0.005 / 1K tokens for GPT-4o |
| text-embedding-ada-002 | $0.0001 / 1K tokens | Very cheap |

For heavy testing, use **gpt-4o-mini** instead — set `CHAT_DEPLOYMENT=gpt-4o-mini` after deploying it.
