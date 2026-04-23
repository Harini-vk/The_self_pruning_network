

## Overview
This project implements a self-pruning neural network for CIFAR-10 image classification.  
The model learns to remove unnecessary connections during training using learnable gate parameters.

---

## Key Idea
Each weight has a gate (0–1):

- Gate ≈ 0 → pruned  
- Gate ≈ 1 → active  

W_pruned = W × sigmoid(gate_scores)

---

## Method
Loss = CrossEntropy + λ × Sparsity Loss  

Sparsity loss pushes gate values toward zero, enabling pruning.

---

## Results

| Lambda | Accuracy (%) | Sparsity (%) |
|--------|-------------|--------------|
| 0.0001 | 49.12       | 0.53         |
| 0.001  | 48.02       | 0.66         |
| 0.01   | 49.13       | 3.95         |

---

## Gate Distribution


<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/dd97e7e2-99b5-454b-bd78-e1bdb85899e7" />


---

## Run

```bash
pip install -r requirements.txt
python training/train.py
