from loader import load_documents
from chunker import chunk_text
from embedder import embed_texts
from vectordb import store_embeddings

docs = load_documents("data/documents")
chunks = []
for d in docs:
    chunks.extend(chunk_text(d))

embeddings = embed_texts(chunks)
store_embeddings(embeddings, chunks)
