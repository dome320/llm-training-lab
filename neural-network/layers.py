import numpy as np 

class DenseLayer:
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * 0.1 
        self.bias = np.zeros(output_size) 

    def forward(self, x):
        self.input = x
        return x @ self.weights + self.bias

    def backward(self, x):

        # weights 
        self.Gw = self.input.T @ x
        # bias 
        self.Gb = np.sum(x, axis=0) 
        # return input 
        return x @ self.weights.T
        

