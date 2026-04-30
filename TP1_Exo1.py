# %% [markdown]
# # Exercice 1 – Vérification de l’installation
# Ce script teste l’importation de PyTorch et affiche sa version.
# Exécutez-le dans votre environnement PyCharm ou via `python TP1_Exo1.py`.

# %%
import torch
import torchvision
import numpy as np
import cv2
import matplotlib
import sys

print(f"Python {sys.version}")
print(f"PyTorch {torch.__version__}")
print(f"Torchvision {torchvision.__version__}")
print(f"NumPy {np.__version__}")
print(f"OpenCV {cv2.__version__}")
print(f"Matplotlib {matplotlib.__version__}")