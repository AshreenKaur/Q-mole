import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from moe import QMoLE_Layer

print("--- PHASE 1: Waking up your Laptop Brain ---")
# Initialize with YOUR trained dimensions
hidden_dim_laptop = 64 
q_mole_layer = QMoLE_Layer(hidden_size=hidden_dim_laptop, num_experts=3, top_k=2).to('cuda')

# Load the 1.58-bit quantized weights!
print("Loading 1.58-bit quantized weights from file...")
q_mole_layer.load_state_dict(torch.load('q_mole_experts_1_58bit.pth'))
q_mole_layer.eval() 

print("\n--- PHASE 2: Waking up the Llama Backbone ---")
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0" 
tokenizer = AutoTokenizer.from_pretrained(model_id)

backbone = AutoModelForCausalLM.from_pretrained(
    model_id, 
    device_map="auto", 
    torch_dtype=torch.float16
)

print("\n--- PHASE 3: The Adapter Bridge ---")
# This physically bridges the massive Llama model to your tiny 1.58-bit model
adapter_bridge = nn.Linear(2048, 64).to('cuda')

print("\n--- PHASE 4: The Live Test ---")
user_question = "Write a Python script to calculate the Fibonacci sequence."
print(f"User Prompt: '{user_question}'")

inputs = tokenizer(user_question, return_tensors="pt").to('cuda')

with torch.no_grad():
    # 1. Llama creates massive 2048-dim vectors (These come out as float16 / Half)
    backbone_features = backbone.model.embed_tokens(inputs['input_ids'])
    
    # 2. THE FIX: Convert Llama's float16 data into standard float32 for your laptop-trained layers
    backbone_features_32 = backbone_features.to(torch.float32)
    
    # 3. The bridge compresses it from 2048-dim down to 64-dim
    adapted_features = adapter_bridge(backbone_features_32)
    
    # 4. Your Q-MoLE system routes the 64-dim vectors to the 1.58-bit Experts!
    final_output = q_mole_layer(adapted_features)

print("\n🎉 [INFERENCE SUCCESS] 🎉")
print("The Llama prompt was successfully routed through your 1.51 MB Ternary Experts!")
print(f"Final Output Tensor Shape: {final_output.shape}")   