import asyncio

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import numpy as np

load_dotenv()

embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")

def basic_embeddings():
    # single text
    text = "What is machine learning"
    single_embedding = embeddings.embed_query(text)
    print(f"Vector dimensions: {len(single_embedding)}")
    print(f"First 5 values: {single_embedding[:5]}")
    print(f"Vector norm {np.linalg.norm(single_embedding):.4f}")

async def batch_embeddings():
    text = [
        "What is machine learning",
        "Explain overfitting in ML"
    ]

    batch_embedding = await embeddings.aembed_documents(text)

    for i, emb in enumerate(batch_embedding):
        print(f"Text {i+1} - Vector dimensions: {len(emb)}")
        print(f"Text {i+1} - First 5 values: {emb[:5]}")
        print(f"Text {i+1} - ")


if __name__ == "__main__":
    # basic_embeddings()
    asyncio.run(batch_embeddings())