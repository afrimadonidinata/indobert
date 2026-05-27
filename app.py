import os
import torch
import ollama
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("Loading local IndoBERT pipeline completely offline...")

# Enforce strict local offline execution
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Internal container path where weights live
INTERNAL_PATH = "/app/local_indobert"

# Load tokenizer and model from the local directory
tokenizer = AutoTokenizer.from_pretrained(INTERNAL_PATH, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(
    INTERNAL_PATH, 
    num_labels=2, 
    local_files_only=True
)

# Connect to Ollama container via Podman network
client = ollama.Client(host='http://ollama-container:11434')

# Mock search results for RAG pipeline evaluation
context = "PT Maju Bersama meluncurkan AI lokal buatan Indonesia pada tahun 2026."
query = "Kapan AI lokal PT Maju Bersama diluncurkan?"

prompt = f"""
Gunakan konteks di bawah ini untuk menjawab pertanyaan dalam Bahasa Indonesia yang baik dan benar.
Konteks: {context}
Pertanyaan: {query}
Jawaban:
"""

print("Sending retrieved context to local generation model...")
try:
    response = client.generate(model='qwen2.5:7b', prompt=prompt)
    print("\n--- Hasil Respon RAG ---")
    print(response['response'])
except Exception as e:
    print(f"Gagal terhubung ke Ollama: {e}")

