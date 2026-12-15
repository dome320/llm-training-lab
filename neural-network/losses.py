import numpy as np 

class MSEloss:

    def forward(self, predictions, targets):
        self.predictions = predictions
        self.targets = targets
        N = predictions.size
        return (1 / N) * np.sum(np.square(predictions - targets))
         

    def backward(self):
        N = self.predictions.size
        return (2 / N) * (self.predictions - self.targets)
