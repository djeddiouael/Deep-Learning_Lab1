# %% [markdown]
# # Exercice 4 – Opérations tensorielles

# %%
import torch

# Addition de deux tenseurs
x1 = torch.rand(2, 3)
x2 = torch.rand(2, 3)
y = x1 + x2
print("X1", x1)
print("X2", x2)
print("Y", y)

# Opération en place (add_)
x1 = torch.rand(2, 3)
x2 = torch.rand(2, 3)
print("X1 (before)", x1)
print("X2 (before)", x2)
x2.add_(x1)          # modification in-place de x2
print("X1 (after)", x1)
print("X2 (after)", x2)

# Redimensionnement (view) et permutation (permute)
x = torch.arange(6)
print("X original", x)
x = x.view(2, 3)
print("X reshaped (2,3)", x)
x = x.permute(1, 0)   # swap dimensions
print("X permuted (3,2)", x)

# Multiplication matricielle (matmul)
x = torch.arange(6).view(2, 3).float()
W = torch.arange(9).view(3, 3).float()
print("x", x)
print("W", W)
h = torch.matmul(x, W)   # équivalent à x @ W
print("h = x @ W", h)