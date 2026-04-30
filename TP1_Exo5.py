# %% [markdown]
# # Exercice 5 – Flux d’images entre OpenCV et PyTorch

# %%
import torch
import torchvision.transforms as T
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import urllib.request

# ---- 1) OpenCV → PyTorch ----
# Chargement d'une image depuis une URL (chat)
url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/640px-Cat_November_2010-1a.jpg"
resp = urllib.request.urlopen(url)
img_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
img_bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Conversion en tensor PyTorch (H,W,C) -> (C,H,W)
tensor_img = torch.from_numpy(img_rgb).float() / 255.0  # normalisation [0,1]
tensor_img = tensor_img.permute(2, 0, 1)
print("Tenseur image shape:", tensor_img.shape)

# ---- 2) PyTorch → OpenCV ----
# Charger directement avec torchvision
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor()
])
# Télécharger à nouveau l'image via PIL
pil_img = Image.open(urllib.request.urlopen(url)).convert('RGB')
tensor_tv = transform(pil_img)  # (C,H,W)
print("Tensor torchvision shape:", tensor_tv.shape)

# Afficher avec matplotlib
plt.imshow(tensor_tv.permute(1, 2, 0))
plt.title("Image torchvision")
plt.axis('off')
plt.show()

# Conversion vers OpenCV (H,W,C) BGR
img_np = (tensor_tv.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
img_bgr_out = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

# Ajout de texte et sauvegarde
cv2.putText(img_bgr_out, "Deep Learning TP1", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.imwrite("exo5/image_opencv_output.jpg", img_bgr_out)
print("Image sauvegardée dans exo5/image_opencv_output.jpg")