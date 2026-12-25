# Q-MoLE: 1.58-bit Quantized Mixture-of-Experts for Edge AI

A research exploring **1.58-bit ternary quantization** for a Mixture-of-Experts model with a **frozen backbone**, **bridge module**, and **domain-specialized experts**. The goal is to reduce memory and compute requirements for edge-oriented inference while preserving stable expert routing and usable output fidelity.


---

## Highlights

- **1.58-bit ternary quantization** with least-squares aligned quantization
- **Frozen backbone + bridge module** for low-bit adaptation
- **Three domain-specialized experts**: narrative, technical, and structural
- **Heterogeneous top-k router** with temperature-scaled routing
- **Reported SQNR:** 6.72 dB
- **Reported sparsity:** 31.03%
- **Reported final training loss:** 2.49
- **Estimated carbon reduction:** 92% vs. a 16-bit MoE (2.45 → 0.18 kg CO2e)
- **ONNX export verified** with opset 18 and `CUDAExecutionProvider`

---

## Architecture

```text
Input tokens
    │
    ▼
Frozen backbone
    │
    ▼
Bridge module
    │
    ▼
Top-k router (temperature-scaled)
    │
    ├── Expert E0: Narrative
    ├── Expert E1: Technical
    └── Expert E2: Structural
    │
    ▼
Ternary expert computation (1.58-bit)
    │
    ▼
Output / task loss
