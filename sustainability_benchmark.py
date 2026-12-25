import matplotlib.pyplot as plt
import numpy as np

# Data grounded in research benchmarks [cite: 194, 212]
expert_names = ['Ternary (1.58-bit)', '4-bit Expert', '8-bit Expert']
energy_per_token = [0.034, 0.034, 0.048] # mJ 
co2_per_inference = [76, 150, 228] # µg [cite: 212]

def simulate_routing(mode="performance"):
    if mode == "performance":
        # Standard routing picks the most accurate (usually heavier)
        counts = [200, 300, 500] 
    else:
        # Green Mode shifts 70% of traffic to the 1.58-bit expert
        counts = [700, 200, 100]
    return counts

perf_counts = simulate_routing("performance")
green_counts = simulate_routing("green")

# Calculate totals
total_co2_perf = sum([c * co2 for c, co2 in zip(perf_counts, co2_per_inference)]) / 1000
total_co2_green = sum([c * co2 for c, co2 in zip(green_counts, co2_per_inference)]) / 1000

# --- PLOTTING THE PROOF ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Graph 1: Expert Selection Shift
x = np.arange(len(expert_names))
width = 0.35
ax1.bar(x - width/2, perf_counts, width, label='Performance Mode', color='#3498db')
ax1.bar(x + width/2, green_counts, width, label='Green Mode (Q-MoLE)', color='#2ecc71')
ax1.set_ylabel('Number of Requests')
ax1.set_title('Expert Selection: Accuracy vs. Sustainability')
ax1.set_xticks(x)
ax1.set_xticklabels(expert_names)
ax1.legend()

# Graph 2: Carbon Impact
modes = ['Performance', 'Green Mode']
emissions = [total_co2_perf, total_co2_green]
ax2.bar(modes, emissions, color=['#e74c3c', '#27ae60'])
ax2.set_ylabel('Total CO2 Emitted (mg per 1k req)')
ax2.set_title('Carbon Footprint Reduction')

plt.tight_layout()
plt.show()

print(f"🌍 Green Mode saved {((total_co2_perf - total_co2_green)/total_co2_perf)*100:.1f}% Carbon!")