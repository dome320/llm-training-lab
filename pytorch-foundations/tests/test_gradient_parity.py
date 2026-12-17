import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Add the NumPy implementation directory to Python's import path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "neural-network"))

from network import NeuralNetwork
from layers import DenseLayer
from activations import ReLU
from losses import CrossEntropyLoss
from optimizers import Adam, SGD

np.random.seed(42)
X = np.random.randn(5, 4)
Y = np.array([0, 2, 1, 0, 2])

network = NeuralNetwork()

# NumPy Implementation
network.add_layer(DenseLayer(4, 8))
network.add_layer(ReLU())
network.add_layer(DenseLayer(8, 3))

entropy = CrossEntropyLoss() 
Y_onehot = np.eye(3)[Y]

output = network.forward(X)
loss = entropy.forward(output, Y_onehot)
network.backward(entropy.backward())



# PyTorch Implementation
X_torch = torch.from_numpy(X)
Y_torch = torch.tensor(Y, dtype=torch.long)

model = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 3)
).double() 

entropy = nn.CrossEntropyLoss()

with torch.no_grad():
    model[0].weight.copy_(torch.from_numpy(network.layers[0].weights.T))
    model[0].bias.copy_(torch.from_numpy(network.layers[0].bias))
    model[2].weight.copy_(torch.from_numpy(network.layers[2].weights.T))
    model[2].bias.copy_(torch.from_numpy(network.layers[2].bias))

output = model.forward(X_torch)
loss = entropy.forward(output, Y_torch)
loss.backward() 


np.testing.assert_allclose(
    network.layers[0].Gw,
    model[0].weight.grad.numpy().T,
    atol=1e-8
)

np.testing.assert_allclose(
    network.layers[0].Gb,
    model[0].bias.grad.numpy(),
    atol=1e-8
)

np.testing.assert_allclose(
    network.layers[2].Gw,
    model[2].weight.grad.numpy().T,
    atol=1e-8
)

np.testing.assert_allclose(
    network.layers[2].Gb,
    model[2].bias.grad.numpy(),
    atol=1e-8
)

print("All 67 parameter gradients match!")





    






    


