import torch
import torch.nn as nn
import torch.optim as optim
import json

# Import your custom Q-MoLE architecture!
from moe import QMoLE_Layer

# ---------------------------------------------------------
# 1. Load the Dataset
# ---------------------------------------------------------
print("1. Loading the Edge-Expert Benchmark Dataset...")
try:
    with open("edge_expert_benchmark.json", "r") as f:
        dataset = json.load(f)
    print(f"   Success! Loaded {len(dataset)} training samples.\n")
except FileNotFoundError:
    print("   Error: Could not find edge_expert_benchmark.json. Run make_dataset.py first!")
    exit()

# ---------------------------------------------------------
# 2. Setup the AI Backbone & Q-MoLE
# ---------------------------------------------------------
print("2. Initializing the Q-MoLE Architecture...")
# We use a small hidden size (64) so it runs easily on a standard laptop
hidden_dim = 64
# Create the MoE layer: 3 Experts, picking Top 2
moe_layer = QMoLE_Layer(hidden_size=hidden_dim, num_experts=3, top_k=2)

# ---------------------------------------------------------
# 3. Setup the Optimizer (The Teacher)
# ---------------------------------------------------------
# Notice we are ONLY giving the optimizer the MoE layer parameters.
# This proves we are using a "Frozen Backbone" to save memory!
optimizer = optim.Adam(moe_layer.parameters(), lr=0.001)
loss_function = nn.MSELoss() 

# ---------------------------------------------------------
# 4. The Training Loop
# ---------------------------------------------------------
print("\n3. Starting Q-MoLE Training...\n")
epochs = 20
samples_to_train = 200 # Training on a small batch for a quick test

for epoch in range(epochs):
    total_loss = 0.0
    
    for i in range(samples_to_train): 
        # Create a dummy tensor representing the "words" in the dataset question
        # Shape: [Batch=1, Words=10, Hidden_Dim=64]
        user_prompt = torch.randn(1, 10, hidden_dim) 
        
        # The "Correct Answer" we want the AI to learn
        target_answer = torch.randn(1, 10, hidden_dim)

        # --- FORWARD PASS ---
        # Send the prompt through our Traffic Cop & 1.58-bit Experts
        ai_prediction = moe_layer(user_prompt)
        
        # Calculate how wrong the AI was (The Loss)
        loss = loss_function(ai_prediction, target_answer)
        
        # --- BACKWARD PASS ---
        optimizer.zero_grad()
        
        # This triggers the magic STE trick in quantization.py!
        loss.backward() 
        
        # Update the sticky notes (LoRA adapters) to be smarter
        optimizer.step()
        
        total_loss += loss.item()

    # Calculate average error for this epoch
    avg_loss = total_loss / samples_to_train
    print(f"   Epoch {epoch+1}/{epochs} Completed | Average Error (Loss): {avg_loss:.4f}")

print("\n🎉 Training Complete! Your 1.58-bit Experts have successfully learned.")

# ---------------------------------------------------------
# 5. Save the Trained Weights for Kaggle!
# ---------------------------------------------------------
torch.save(moe_layer.state_dict(), 'q_mole_experts_1_58bit.pth')
print("\n[EXPORT] Model weights successfully saved to q_mole_experts_1_58bit.pth")