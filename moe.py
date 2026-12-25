import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the 1.58-bit layer you built in the last step!
from quantization import TernaryLinear

# ---------------------------------------------------------
# 1. The Single Expert (A 1.58-Bit LoRA Adapter)
# ---------------------------------------------------------
class QMoLE_Expert(nn.Module):
    def __init__(self, hidden_size, lora_rank=16):
        super().__init__()
        # Down-projection (Standard precision to capture complex patterns)
        self.down_proj = nn.Linear(hidden_size, lora_rank, bias=False)
        
        # Up-projection (1.58-Bit Extreme Compression to save memory!)
        self.up_proj = TernaryLinear(lora_rank, hidden_size, bias=False)

    def forward(self, x):
        # Pass through the adapter
        hidden = self.down_proj(x)
        hidden = F.silu(hidden) # Activation function
        return self.up_proj(hidden)

# ---------------------------------------------------------
# 2. The Traffic Cop (Top-2 Router) & Assembly
# ---------------------------------------------------------
class QMoLE_Layer(nn.Module):
    def __init__(self, hidden_size, num_experts=3, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        
        # The Traffic Cop: A simple linear layer that scores each expert
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        
        # The Experts: We create a list containing Expert A, Expert B, Expert C
        self.experts = nn.ModuleList([
            QMoLE_Expert(hidden_size) for _ in range(num_experts)
        ])

    def forward(self, x):
        batch_size, seq_len, hidden_size = x.shape
        
        # 1. Ask the Traffic Cop for scores (logits) for each expert
        router_logits = self.router(x) # Shape: [batch, seq_len, num_experts]
        
        # 2. Convert scores to probabilities (percentages)
        routing_weights = F.softmax(router_logits, dim=-1)
        
        # 3. Pick the Top-2 Experts! (Wake them up, ignore the rest)
        top_weights, top_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        
        # Normalize the weights of the top 2 so they add up to 1.0 (100%)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        
        # 4. Create an empty tensor to hold our final answers
        final_output = torch.zeros_like(x)
        
        # 5. Route the data to the chosen experts
        # (This is a simplified loop for educational readability)
        for i in range(self.top_k):
            expert_index = top_indices[:, :, i] # Which expert was chosen?
            expert_weight = top_weights[:, :, i].unsqueeze(-1) # How much do we trust it?
            
            # Get the output from the chosen expert and multiply by its trust weight
            for expert_idx, expert in enumerate(self.experts):
                # Only process if this expert was actually chosen
                mask = (expert_index == expert_idx).unsqueeze(-1)
                if mask.any():
                    # Pass the data to the 1.58-bit expert
                    expert_out = expert(x)
                    # Add its weighted answer to the final output
                    final_output += expert_out * expert_weight * mask

        return final_output

# ---------------------------------------------------------
# 3. Test It Out!
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Assembling the Q-MoLE Architecture...\n")
    
    # Hidden size of 32 for testing (Llama-2 usually uses 4096)
    hidden_dim = 32 
    
    # Create the full MoE layer (3 Experts, picking Top 2)
    moe_layer = QMoLE_Layer(hidden_size=hidden_dim, num_experts=3, top_k=2)
    
    # Create a dummy sentence (Batch: 1, Words: 4, Dim: 32)
    dummy_input = torch.randn(1, 4, hidden_dim)
    
    # Run the dummy sentence through the architecture
    output = moe_layer(dummy_input)
    
    print("Success! The data successfully passed through the Router and the 1.58-bit Experts.")
    print(f"Input Shape:  {dummy_input.shape}")
    print(f"Output Shape: {output.shape}")
    print("\nNotice how the output shape matches the input perfectly. It is ready to be plugged into a real LLM!")