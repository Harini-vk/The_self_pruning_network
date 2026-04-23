import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from models.network import PrunableNet
from utils.sparsity import sparsity_loss, calculate_sparsity
from training.evaluate import evaluate
from models.prunable_layer import PrunableLinear


# DATA
transform = transforms.ToTensor()

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform
)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform
)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)


# TRAIN FUNCTION
def train_model(lambda_val):
    model = PrunableNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 15

    for epoch in range(epochs):
        for images, labels in trainloader:
            optimizer.zero_grad()

            outputs = model(images)
            ce_loss = criterion(outputs, labels)
            sp_loss = sparsity_loss(model)

            loss = ce_loss + lambda_val * sp_loss
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1} done")

    acc = evaluate(model, testloader)
    sparsity = calculate_sparsity(model)

    return acc, sparsity, model


# RUN EXPERIMENTS
lambda_values = [1e-4, 1e-3, 1e-2]

results = []
best_model = None
best_sparsity = -1

for lam in lambda_values:
    print(f"\nTraining with lambda = {lam}")
    acc, sp, model = train_model(lam)
    print(f"Accuracy: {acc:.2f}% | Sparsity: {sp:.2f}%")

    results.append((lam, acc, sp))

    # Select best model based on sparsity
    if sp > best_sparsity:
        best_sparsity = sp
        best_model = model


# PRINT RESULTS
print("\nFinal Results:")
for r in results:
    print(f"Lambda: {r[0]}, Accuracy: {r[1]:.2f}%, Sparsity: {r[2]:.2f}%")


# 📊 HISTOGRAM (REQUIRED)
all_gates = []

for module in best_model.modules():
    if isinstance(module, PrunableLinear):
        gates = module.get_gate_values().detach().cpu().numpy().flatten()
        all_gates.extend(gates)

plt.hist(all_gates, bins=50)
plt.title("Distribution of Gate Values")
plt.xlabel("Gate Value")
plt.ylabel("Frequency")

# Save image for report
plt.savefig("gate_distribution.png")

plt.show()