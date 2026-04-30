# %% [markdown]
# # Exercice 7 – Perceptron Multicouche (MLP) sur MNIST

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import numpy as np
from time import time
import os

# Configuration de base
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Transformation : aplatir 28x28 -> 784 et normaliser
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # moyenne/écart-type MNIST
])

# Chargement des datasets
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# %% [markdown]
# ## a) Définition du modèle MLP (784 → 128 → 10)

# %%
class MLP(nn.Module):
    def __init__(self, input_size=784, hidden_size=128, num_classes=10):
        super(MLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# %% [markdown]
# ## b) Entraînement avec différents optimiseurs (batch=64, epochs=3)

# %%
def train_model(model, train_loader, optimizer, criterion, epochs=3):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

def evaluate_model(model, test_loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    return acc, f1

batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

optimizers = {
    'Adam': optim.Adam,
    'SGD': optim.SGD,
    'RMSprop': optim.RMSprop
}
results = {}
criterion = nn.CrossEntropyLoss()

for opt_name, opt_cls in optimizers.items():
    print(f"\n--- Optimiseur : {opt_name} ---")
    model = MLP().to(device)
    optimizer = opt_cls(model.parameters(), lr=0.001)
    start = time()
    train_model(model, train_loader, optimizer, criterion, epochs=3)
    acc, f1 = evaluate_model(model, test_loader)
    elapsed = time() - start
    results[opt_name] = {'accuracy': acc, 'f1': f1, 'time': elapsed}
    print(f"Test Accuracy: {acc:.4f}, F1-score: {f1:.4f}, Temps: {elapsed:.1f}s")

# %% [markdown]
# ## c) Étude de l’impact du batch size et du nombre d’époques (Adam)

# %%
def run_experiment(batch_sizes, epochs_list):
    table = {}
    for bs in batch_sizes:
        train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True)
        for ep in epochs_list:
            print(f"\nBatch={bs}, Epochs={ep}")
            model = MLP().to(device)
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            train_model(model, train_loader, optimizer, criterion, epochs=ep)
            acc, f1 = evaluate_model(model, test_loader)
            table[(bs, ep)] = (acc, f1)
            print(f"Accuracy: {acc:.4f}, F1: {f1:.4f}")
    return table

batch_sizes = [32, 64, 128, 256]
epochs_list = [5, 10, 15, 20]
results_table = run_experiment(batch_sizes, epochs_list)

# Affichage des tableaux récapitulatifs
print("\n" + "="*60)
print("Accuracy (%)")
print("Batch\\Ep | " + " | ".join(f"e={e:2d}" for e in epochs_list))
print("-"*60)
for bs in batch_sizes:
    row = f" {bs:4d}   |"
    for ep in epochs_list:
        acc, _ = results_table[(bs, ep)]
        row += f" {acc*100:5.2f} |"
    print(row)

print("\nF1-score macro")
print("Batch\\Ep | " + " | ".join(f"e={e:2d}" for e in epochs_list))
print("-"*60)
for bs in batch_sizes:
    row = f" {bs:4d}   |"
    for ep in epochs_list:
        _, f1 = results_table[(bs, ep)]
        row += f" {f1:.4f} |"
    print(row)

# %% [markdown]
# ## d) Sauvegarde du meilleur modèle

# %%
# On reprend le meilleur couple (ex: batch=64, epochs=20)
best_model = MLP().to(device)
final_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
optimizer = optim.Adam(best_model.parameters(), lr=0.001)
train_model(best_model, final_loader, optimizer, criterion, epochs=20)

os.makedirs('exo7', exist_ok=True)
torch.save(best_model.state_dict(), 'exo7/mnist_mlp.pth')
print("Modèle sauvegardé dans exo7/mnist_mlp.pth")