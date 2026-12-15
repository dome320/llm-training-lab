from network import NeuralNetwork
from layers import DenseLayer
from activations import ReLU, sigmoid
import numpy as np

network = NeuralNetwork()

network.add_layer(DenseLayer(2, 4))
network.add_layer(ReLU())
network.add_layer(DenseLayer(4, 3))
network.add_layer(sigmoid())

x = np.array([2, 3])

print(network.forward(x))