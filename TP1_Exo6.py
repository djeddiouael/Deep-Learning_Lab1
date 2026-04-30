# %% [markdown]
# # Exercice 6 – Descente de gradient sur f(x)=x² - 4x + 4

# %%
import torch
import matplotlib.pyplot as plt

# 1) Initialisation
x = torch.tensor([10.0], requires_grad=True)
lr = 0.1
history = []

# 2) Descente de gradient manuelle
for i in range(50):
    f = x**2 - 4*x + 4      # forward
    f.backward()            # calcul du gradient
    with torch.no_grad():
        x -= lr * x.grad    # mise à jour
        x.grad.zero_()      # remise à zéro
    history.append(f.item())
    if (i+1) % 10 == 0:
        print(f"Itération {i+1}: x = {x.item():.6f}, f(x) = {f.item():.6f}")

# 3) Automatisation avec SGD
x = torch.tensor([10.0], requires_grad=True)
optim_sgd = torch.optim.SGD([x], lr=0.1)
for i in range(50):
    optim_sgd.zero_grad()
    f = x**2 - 4*x + 4
    f.backward()
    optim_sgd.step()
    if (i+1) % 10 == 0:
        print(f"SGD It {i+1}: x = {x.item():.6f}")

# 4) Optimiseur Adam
x = torch.tensor([10.0], requires_grad=True)
optim_adam = torch.optim.Adam([x], lr=0.1)
for i in range(50):
    optim_adam.zero_grad()
    f = x**2 - 4*x + 4
    f.backward()
    optim_adam.step()
    if (i+1) % 10 == 0:
        print(f"Adam It {i+1}: x = {x.item():.6f}")

# 5) Critère d'arrêt automatique avec Adam
x = torch.tensor([10.0], requires_grad=True)
optim = torch.optim.Adam([x], lr=0.1)
eps = 1e-6
count = 0
while True:
    optim.zero_grad()
    f = x**2 - 4*x + 4
    f.backward()
    grad_norm = x.grad.abs().item()
    if grad_norm < eps:
        break
    optim.step()
    count += 1
print(f"Convergence Adam après {count} itérations, x = {x.item():.6f}")

# 6) Visualisation de la perte (reprise avec Adam + historique)
x = torch.tensor([10.0], requires_grad=True)
optim = torch.optim.Adam([x], lr=0.05)
loss_history = []

for i in range(100):
    optim.zero_grad()
    f = x**2 - 4*x + 4
    f.backward()
    optim.step()
    loss_history.append(f.item())
    if (i+1) % 20 == 0:
        print(f"Étape {i+1}: loss = {f.item():.6f}")

plt.plot(loss_history)
plt.xlabel("Itération")
plt.ylabel("f(x)")
plt.title("Évolution de la perte (Adam)")
plt.grid(True)
plt.show()