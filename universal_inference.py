import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from moe import QMoLE_Layer

# --- CONFIGURATION TOGGLE ---
# Change to "Llama-2-7b-hf" for the heavy version (Requires HuggingFace Login)
MODEL_CHOICE = "TinyLlama/TinyLlama-1.1B-Chat-v1.0" 

print(f"🚀 Initializing Universal Bridge for: {MODEL_CHOICE}")

# 1. Load Backbone (TinyLlama or Llama-2)
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHOICE)
backbone = AutoModelForCausalLM.from_pretrained(
    MODEL_CHOICE, 
    device_map="auto", 
    torch_dtype=torch.float16
)

# 2. DYNAMIC DIMENSION DETECTION
# TinyLlama = 2048, Llama-2-7B = 4096
backbone_dim = backbone.config.hidden_size 
expert_dim = 64 # Your laptop-trained expert dimension

# 3. BUILD THE UNIVERSAL ADAPTER BRIDGE
# This is the "Out-of-the-Box" add-on that connects ANY Llama to your Experts
adapter_bridge = nn.Linear(backbone_dim, expert_dim).to('cuda').to(torch.float32)

# 4. LOAD YOUR TERNARY EXPERTS
q_mole_layer = QMoLE_Layer(hidden_size=expert_dim, num_experts=3, top_k=2).to('cuda')
q_mole_layer.load_state_dict(torch.load('q_mole_experts_1_58bit.pth'))
q_mole_layer.eval()

print(f"✅ Bridge Built: {backbone_dim}-dim Backbone -> {expert_dim}-dim Ternary Experts")

# 5. THE TEST
prompt = "Explain the legend of the hidden temple in a mysterious tone."
inputs = tokenizer(prompt, return_tensors="pt").to('cuda')

with torch.no_grad():
    # Extract features from whatever backbone is loaded
    raw_features = backbone.model.embed_tokens(inputs['input_ids']).to(torch.float32)
    
    # Bridge the dimensions
    bottleneck_features = adapter_bridge(raw_features)
    
    # Run through your 1.58-bit Experts
    output = q_mole_layer(bottleneck_features)

print("\n🎉 [UNIVERSAL INFERENCE SUCCESS] 🎉")
print(f"Backbone: {MODEL_CHOICE} | Output Shape: {output.shape}")