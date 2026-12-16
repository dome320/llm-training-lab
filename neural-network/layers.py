import numpy as np 

class DenseLayer:
    def __init__(self, input_size, output_size, initialization="xavier"):

        if initialization.lower() == "he":
            variance = 2 / (input_size)
            self.weights = np.random.normal(0, np.sqrt(variance), (input_size, output_size))
        elif initialization.lower() == "xavier":
            variance = 2 / (input_size + output_size)
            self.weights = np.random.normal(0, np.sqrt(variance), (input_size, output_size))
        elif initialization.lower() == "normal":
            self.weights = np.random.randn(input_size, output_size) * 0.1 
        else:
            raise ValueError(f"Invalid initialization method: {initialization}")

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
        

