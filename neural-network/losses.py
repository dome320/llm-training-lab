import numpy as np 
from activations import Softmax

class MSEloss:
    def forward(self, predictions, targets):
        self.predictions = predictions
        self.targets = targets
        N = predictions.size
        return (1 / N) * np.sum(np.square(predictions - targets))
         

    def backward(self):
        N = self.predictions.size
        return (2 / N) * (self.predictions - self.targets)

class CrossEntropyLoss:
    def forward(self, logits, targets):
        s = Softmax() 
        self.probabilities = s.forward(logits)
        self.targets = targets
        B = targets.shape[0]
        self.B = B 
        return -1 * (1/B) * np.sum(targets *  np.log(np.maximum(np.finfo(float).eps , self.probabilities)))

    def backward(self):
        return (self.probabilities - self.targets) / self.B
        
