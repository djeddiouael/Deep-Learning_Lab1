# TP1 – Deep Learning with PyTorch

This repository contains the solutions for Deep Learning TP1 exercises using PyTorch.

## Exercises Overview

| Exercise | Topic | File |
|----------|-------|------|
| 1 | Environment verification | `TP1_Exo1.py` |
| 2 | Tensor manipulation | `TP1_Exo2.py` |
| 3 | NumPy ↔ PyTorch tensor conversion | `TP1_Exo3.py` |
| 4 | Tensor operations (addition, in-place, reshape, matmul) | `TP1_Exo4.py` |
| 5 | OpenCV ↔ PyTorch image pipeline | `TP1_Exo5.py` |
| 6 | Gradient descent on *f(x)=x²-4x+4* | `TP1_Exo6.py` |
| 7 | Multi-Layer Perceptron on MNIST | `TP1_Exo7.py` |

## Installation

All dependencies are listed in `requirements.txt`. Install them with:

```bash
pip install -r requirements.txt
```

### Main Libraries

- **PyTorch & Torchvision** – Deep learning framework
- **NumPy & Matplotlib** – Numerical computing and visualization
- **OpenCV** – Computer vision library
- **Scikit-learn** – Machine learning utilities
- **Jupyter** – Interactive notebooks

## How to Use

Each exercise has a corresponding Python script (`TP1_ExoN.py`) that can be run:

- Directly in an IDE (PyCharm, VS Code)
- From the terminal: `python TP1_ExoN.py`

### Converting Scripts to Notebooks (Optional)

If you want to create interactive Jupyter notebooks from the `.py` files:

```bash
pip install jupytext
jupytext --to notebook TP1_Exo1.py -o TP1_Exo1.ipynb
```

## Notes

- **Exercise 6** visualizes the loss curve and compares SGD vs Adam optimizers
- **Exercise 7** trains an MLP on MNIST and saves the best model as `mnist_mlp.pth`
- Outputs and visualizations are saved in the corresponding exercise directories

## Project Structure

```
.
├── README.md
├── requirements.txt
├── TP1_Exo1.py
├── TP1_Exo2.py
├── TP1_Exo3.py
├── TP1_Exo4.py
├── TP1_Exo5.py
├── TP1_Exo6.py
└── TP1_Exo7.py
```