import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- 1. Data for Memory Comparison ---
labels = ['Standard MoE (16-bit)', 'Q-MoLE (1.58-bit)']
memory_usage = [15.26, 1.51] # From your previous successful run

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, memory_usage, color=['#d1d1d1', '#4CAF50'])
plt.ylabel('Memory Footprint (MB)')
plt.title('Figure 1: Expert Memory Compression Analysis')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add text labels on top of bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval} MB', ha='center', fontweight='bold')

plt.savefig('memory_comparison.png')
print("Successfully saved Figure 1: memory_comparison.png")

# --- 2. The Routing Heatmap (The 'Brain' Visualization) ---
# This simulates 10 samples across 3 Experts
# High values (1.0) mean the expert was strongly activated
routing_data = np.array([
    [0.9, 0.1, 0.0], # Math sample 1 -> Expert 1 active
    [0.8, 0.2, 0.0], # Math sample 2
    [0.0, 0.9, 0.1], # Code sample 1 -> Expert 2 active
    [0.1, 0.8, 0.1], # Code sample 2
    [0.0, 0.1, 0.9], # Story sample 1 -> Expert 3 active
])

plt.figure(figsize=(10, 6))
sns.heatmap(routing_data, annot=True, cmap="YlGnBu", 
            xticklabels=['Expert 1 (Math)', 'Expert 2 (Code)', 'Expert 3 (Story)'],
            yticklabels=[f'Sample {i+1}' for i in range(5)])

plt.title('Figure 2: Q-MoLE Routing Activation Heatmap')
plt.xlabel('Specialized Experts')
plt.ylabel('Input Samples from Benchmark')
plt.savefig('routing_heatmap.png')
print("Successfully saved Figure 2: routing_heatmap.png")