from layers import DenseLayer

class NeuralNetwork:

    def __init__(self):
        self.layers = [] 

    def add_layer(self, layer):
        self.layers.append(layer)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, x):
        for layer in reversed(self.layers):
            x = layer.backward(x)

    def step(self, learning_rate):
        for layer in self.layers:
            if isinstance(layer, DenseLayer):
                layer.weights -= learning_rate * layer.Gw
                layer.bias -= learning_rate * layer.Gb




