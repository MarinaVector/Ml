import sys
import numpy as np
import torch
print(f"Python: {sys.version}")
print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA доступна: {torch.cuda.is_available()}")
if torch.cuda.is_available():
 print(f"GPU: {torch.cuda.get_device_name(0)}")
# Мини-тест тензоров
x = torch.rand(3, 3)
y = x @ x.T
print(f"Тензор {x.shape} умножен на себя транспонированного: {y.shape}")
print("Все работает!")
