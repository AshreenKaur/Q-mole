import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------
# 1. The Straight-Through Estimator (STE) Trick
# ---------------------------------------------------------
class TernaryQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight):
        # Calculate a scaling factor (the average size of the weights)
        # This helps stabilize the math when we throw away the decimals
        scale = weight.abs().mean().clamp(min=1e-5)
        
        # Scale the weights, round them to nearest integer, and lock them to [-1, 0, 1]
        scaled_weight = weight / scale
        quantized_weight = torch.round(scaled_weight).clamp(-1, 1)
        
        # Return the 1.58-bit weights (multiplied back by scale for math consistency)
        return quantized_weight * scale

    @staticmethod
    def backward(ctx, grad_output):
        # THE STE TRICK: 
        # During backpropagation, the derivative of a rounding function is zero, which breaks training.
        # We pretend the rounding never happened and pass the gradient straight through to the original weights!
        return grad_output

# ---------------------------------------------------------
# 2. The 1.58-Bit Linear Layer (Your "Micro-Chip")
# ---------------------------------------------------------
class TernaryLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Initialize standard "heavy" weights
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

    def forward(self, x):
        # Apply our 1.58-bit compression to the weights BEFORE doing the math
        quantized_weights = TernaryQuantize.apply(self.weight)
        
        # Perform standard linear transformation (y = xW^T + b) using the tiny weights
        return F.linear(x, quantized_weights, self.bias)

# ---------------------------------------------------------
# 3. Test It Out!
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Building a 1.58-bit Micro-Chip...\n")
    
    # Create our custom layer (Imagine this is one piece of the Math Expert)
    expert_layer = TernaryLinear(in_features=8, out_features=4)
    
    # Let's look at the standard heavy weights
    print("1. Original Heavy Weights (Notice the long decimals):")
    print(expert_layer.weight.data)
    
    # Now let's apply our quantization trick
    scale = expert_layer.weight.abs().mean()
    quantized_w = TernaryQuantize.apply(expert_layer.weight) / scale
    
    print("\n2. Crushed 1.58-Bit Weights (Perfect -1, 0, 1 states):")
    print(quantized_w.data)
    
    print("\nSuccess! Your extreme edge-compression mechanism works.")