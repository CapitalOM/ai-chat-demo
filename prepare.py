from openai import OpenAI
import sqlite3
import numpy as np

client = OpenAI()

# TODO: load data from data folder

# Chunk text
CHUNK_SIZE = 0 # TODO: Set chunk size
chunks = [] # TODO: Split text into chunks of CHUNK_SIZE

# Create DB
conn = sqlite3.connect("vectors.db")
db = conn.cursor()

db.execute("DROP TABLE IF EXISTS chunks")

# TODO: create table
QUERY = """
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT,
    embedding BLOB
)
"""
db.execute(QUERY)

# TODO: insert chunks
# 1. Embed each chunk
# 2. Store content and embedding in DB
for chunk in chunks:
    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=chunk
    ).data[0].embedding
    emb_bytes = np.array(emb, dtype=np.float32).tobytes()
    db.execute("INSERT INTO chunks (content, embedding) VALUES (?, ?)", 
              (chunk, sqlite3.Binary(emb_bytes)))

conn.commit()
conn.close()

print("Prepared and stored embeddings.")
