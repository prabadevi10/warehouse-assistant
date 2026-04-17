import streamlit as st
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import T5ForConditionalGeneration, T5Tokenizer

# ---------- Load Model ----------
@st.cache_resource
def load_model():
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    tokenizer = T5Tokenizer.from_pretrained('google/flan-t5-small')
    model = T5ForConditionalGeneration.from_pretrained('google/flan-t5-small')
    return embedder, tokenizer, model

embedder, tokenizer, t5_model = load_model()

# ---------- Load Data ----------
with open("products.json") as f:
    products = json.load(f)

texts = [p["description"] for p in products]

# ---------- Create Embeddings ----------
embeddings = embedder.encode(texts)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# ---------- OpenAI Client ----------
# Removed, using local model instead


import requests

def get_ai_response(query, context):
    prompt = f"Based on the warehouse data provided, answer the query: {query}. Context: {context}"

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    outputs = t5_model.generate(input_ids, max_new_tokens=100)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# Removed unused code


# ---------- UI ----------
st.title("📦 Warehouse AI Assistant")

query = st.text_input("Ask your query")

if query:
    query_vector = embedder.encode([query])
    D, I = index.search(query_vector, k=2)

    st.subheader("🔍 Semantic Results")
    context = ""
    for i in I[0]:
        product = products[i]
        st.write(f"**{product['name']}** - ${product['price']} - Stock: {product['stock']}")
        context += product["description"] + "\n"

    st.subheader("🤖 AI Response")
    answer = get_ai_response(query, context)
    st.write(answer)
