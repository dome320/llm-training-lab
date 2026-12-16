import numpy as np  

class ReLU():    
    def forward(self, x):
        self.input = x
        return np.maximum(0, x)

    def backward(self, x):
        return x * self.relu_derivative(self.input)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

class sigmoid():
    def forward(self, x):
        self.input = x
        return 1 / (1 + np.exp(-x))

    def backward(self, x):
        return x * self.sigmoid_derivative(self.input)
    
    def sigmoid_derivative(self, x):
        sig = self.forward(x)
        return sig * (1 - sig)
     
class tanh():
    def forward(self, x):
        self.input = x
        return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

    def backward(self, x):
        return x * self.tanh_derivative(self.input)
    
    def tanh_derivative(self, x):
        return 1 - self.forward(x)**2


class Softmax():
    def forward(self, x):
        output = x.copy()
        m = np.max(x, axis=1, keepdims=True)
        output -= m
        output = np.exp(output)
        return output / np.sum(output, axis=1, keepdims=True)
    

