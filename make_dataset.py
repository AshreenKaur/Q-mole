from datasets import load_dataset
import json
import random

print("Downloading textbooks... This might take a minute depending on your VPN speed!")

# 1. Download 1,000 samples of each dataset
# GSM8K (Math Word Problems)
math_data = load_dataset("gsm8k", "main", split="train[:1000]")

# MBPP (Python Coding Problems)
code_data = load_dataset("mbpp", split="train[:1000]")

# TinyStories (Creative Fairy Tales)
story_data = load_dataset("roneneldan/TinyStories", split="train[:1000]")

print("Formatting and mixing the cocktail...")
mixed_dataset = []

# 2. Format Math Data
for item in math_data:
    mixed_dataset.append({
        "domain": "math",
        "instruction": item["question"],
        "output": item["answer"]
    })

# 3. Format Code Data
for item in code_data:
    mixed_dataset.append({
        "domain": "code",
        "instruction": item["text"],  # The English prompt (e.g., "Write a python function to...")
        "output": item["code"]        # The actual Python code
    })

# 4. Format Story Data
for item in story_data:
    mixed_dataset.append({
        "domain": "story",
        "instruction": "Write a short, creative children's story.",
        "output": item["text"]
    })

# 5. Shuffle the data! 
# We don't want the AI to learn all math, then all code. It needs to be mixed.
random.shuffle(mixed_dataset)

# 6. Save it to your computer
file_name = "edge_expert_benchmark.json"
with open(file_name, "w") as f:
    json.dump(mixed_dataset, f, indent=4)

print(f"Success! Saved {len(mixed_dataset)} mixed examples to {file_name}")