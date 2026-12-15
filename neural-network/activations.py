import numpy as np  

class ReLU():
    def forward(self, x):
        return np.maximum(0, x)

class sigmoid():
    def forward(self, x):
        return 1 / (1 + np.exp(-x))
     
class tanh():
    def forward(self, x):
        return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

'''
def relu_derivative(x):
    return 0 if x < 1 else 1

def sigmoid_derivative(x):
    sig = sigmoid(x)
    return sig * (1 - sig)

def tanh_derivative(x):
    return 1 - tanh(x)**2

'''