import os
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY_LOCAL"))

# create a new index
index_name = "demo-rag"
if index_name not in [i["name"] for i in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=1536,  # compatível com embeddings OpenAI
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
# connect to the index
index = pc.Index(index_name)

# create embeddings for the texts
texts = [
    "Machine Learning is a subset of AI.",
    "Luis Felipe is a software engineer from Brazil.",
    "Vector databases enable semantic search.",
    "RAG combines retrieval and generation."
    "Retrieval-Augmented Generation is a technique that combines retrieval and generation to create a more accurate and relevant response.",
    "Some known vector databases are Pinecone, Chroma, Faiss, and Qdrant.",
]

embeddings = [
    client.embeddings.create(input=text, model="text-embedding-3-small").data[0].embedding
    for text in texts
]

# upsert the vectors into the index (Pinecone)
vectors = [(f"id-{i}", embeddings[i], {"text": texts[i]}) for i in range(len(texts))]
index.upsert(vectors=vectors)

# query the index
query = input("Digite sua pergunta: ")
query_embedding = client.embeddings.create(
    input=query, model="text-embedding-3-small"
).data[0].embedding

results = index.query(vector=query_embedding, top_k=3, include_metadata=True)

for match in results["matches"]:
    print(match["score"], "-", match["metadata"]["text"])

# answer the question with the context and LLM generation
context = " ".join([m["metadata"]["text"] for m in results["matches"]])
prompt = f"Answer based on context and NEVER complement with your own knowledge or make up information:\n{context}\n\nQuestion: {query}"

answer = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}]
)
print(answer.choices[0].message.content)
