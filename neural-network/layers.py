import numpy as np 

class DenseLayer:
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * 0.1 
        self.bias = np.zeros(output_size) 

    def forward(self, x):
        return x @ self.weights + self.bias
        

