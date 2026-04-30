# %% [markdown]
# # Exercice 3 – Conversion NumPy ↔ tenseurs PyTorch

# %%
import torch
import numpy as np

# NumPy → Tensor
np_arr = np.array([[1, 2], [3, 4]])
tensor = torch.from_numpy(np_arr)
print("Numpy array:", np_arr)
print("PyTorch tensor:", tensor)

# Tensor → NumPy
tensor = torch.arange(4)
np_arr = tensor.numpy()
print("PyTorch tensor:", tensor)
print("Numpy array:", np_arr)