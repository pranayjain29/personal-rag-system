from sentence_transformers import SentenceTransformer, util
import numpy as np

def chunk_text(text, chunk_size=100, overlap=20):
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
        if end >= text_length:
            break
    
    return chunks

def text_to_vector(text, model, chunk_size=None, overlap=20):
    # Chunk document if chunk_size provided
    if chunk_size:
        chunks = chunk_text(text, chunk_size, overlap)
        print(f"Document split into {len(chunks)} chunks: {chunks}")
    else:
        chunks = [text]
        print(f"Query (no chunking): '{text}'")
    
    embeddings = model.encode(chunks)
    return embeddings, chunks

# Load model once
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Document (with chunking)
document = "Hi I am Pranay Jain. I am an engineer by profession. I like to read books and love playing cricket."
doc_embeddings, doc_chunks = text_to_vector(document, model, chunk_size=25, overlap=5)

# Query (no chunking)
query = "My hobbies?"
query_embedding, _ = text_to_vector(query, model, chunk_size=None)

# Calculate similarity scores
similarities = util.cos_sim(query_embedding, doc_embeddings)[0]

# Find most relevant chunk
best_chunk_idx = similarities.argmax()
best_chunk = doc_chunks[best_chunk_idx]
best_score = similarities[best_chunk_idx].item()

print("\n" + "="*60)
print("RAG RETRIEVAL RESULTS")
print("="*60)
print(f"Query: '{query}'")
print(f"Document: '{document}'")
print(f"\nSimilarity Scores:")
for i, (chunk, score) in enumerate(zip(doc_chunks, similarities)):
    print(f"  Chunk {i+1}: '{chunk}' -> Score: {score:.4f}")
print(f"\n✓ Most Relevant Chunk: '{best_chunk}' (Score: {best_score:.4f})")