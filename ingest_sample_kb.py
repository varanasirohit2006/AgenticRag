from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.rag.vectorstore import add_documents
from app.services.ingestion import ingest_pdf

settings = get_settings()

folder = Path(settings.sample_kb_dir)
files = [p for p in folder.iterdir() if p.is_file()]

all_chunks = []
splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)

for path in files:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        all_chunks.extend(ingest_pdf(path, provider="local"))
    elif suffix in {".md", ".txt"}:
        docs = TextLoader(str(path), encoding="utf-8").load()
        all_chunks.extend(splitter.split_documents(docs))

ids = add_documents(all_chunks)
print(f"Indexed {len(files)} files -> {len(all_chunks)} chunks -> {len(ids)} Pinecone vectors")
