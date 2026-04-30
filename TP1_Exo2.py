# %% [markdown]
# # Exercice 2 – Manipulation des tenseurs PyTorch

# %%
import torch

# Tenseur 1D de uns
a = torch.ones(5)
print(f"1D Tensor with ones : {a}")

# Tenseur 1D de zéros
b = torch.zeros(5)
print(f"1D Tensor with zeros : {b}")

# Tenseur 1D avec valeurs personnalisées
d = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
print(f"Custom 1D tensor : {d}")

# Tenseurs 2D
e = torch.zeros(3, 2)
print(f"2D zeros:\n{e}")
f = torch.ones(3, 2)
print(f"2D ones:\n{f}")
g = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(f"2D custom:\n{g}")

# Tenseur 2D aléatoire (distribution normale)
c = torch.randn((2, 2))
print(f"2D random normal:\n{c}")

# Tenseur 3D
h = torch.tensor([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]])
print(f"3D tensor:\n{h}")

# Forme des tenseurs
print(f"Shape of h: {h.shape}")
print(f"Shape of g: {g.shape}")
print(f"Shape of d: {d.shape}")

# Accès aux éléments
print(f"d[2]: {d[2]}")
print(f"All elements of d: {d[:]}")
print(f"All elements of g: {g[:]}")
print(f"g[1,0]: {g[1,0]}")
print(f"g[1][0]: {g[1][0]}")
print(f"h[1,0,0]: {h[1,0,0]}")
print(f"h[1][0][0]: {h[1][0][0]}")