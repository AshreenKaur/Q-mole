import torch
import json
from transformers import AutoTokenizer
from moe import QMoLE_Layer

# 1. Load the real JSON Textbooks
with open("edge_expert_benchmark.json", "r") as f:
    data = json.load(f)

# 2. Setup the "Small" Backbone (Representing Llama-2)
# We use a hidden size of 128 to keep it fast
hidden_dim = 128
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased") # Simple tokenizer for testing
model = QMoLE_Layer(hidden_size=hidden_dim, num_experts=3, top_k=2)

# 3. Data Processing Function
def prepare_batch(sample_index):
    item = data[sample_index]
    text = item['instruction']
    
    # Convert Text -> Numbers (Tokens)
    inputs = tokenizer(text, return_tensors="pt", padding='max_length', max_length=10, truncation=True)
    
    # Create a "Mini-Backbone" (Embedding) to turn tokens into vectors
    # This simulates the Frozen Llama-2-7B output
    embedding_layer = torch.nn.Embedding(tokenizer.vocab_size, hidden_dim)
    with torch.no_grad(): # Keep it frozen!
        vectors = embedding_layer(inputs['input_ids'])
    
    return vectors

# 4. The Real Connection Test
print("--- Connecting JSON to Q-MoLE ---")
sample_vector = prepare_batch(0) # Take the first math question
print(f"Input Vector Shape (from JSON): {sample_vector.shape}")

# Pass the real data through the Traffic Cop and 1.58-bit Experts
output = model(sample_vector)

print(f"Output Vector Shape (after MoE): {output.shape}")
print("\n[SUCCESS] The JSON data is now flowing through the 1.58-bit architecture!")