from layers import DenseLayer
import numpy as np 

class SGD:
    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def step(self, layers):
        for layer in layers:
            if isinstance(layer, DenseLayer):
                layer.weights -= self.learning_rate * layer.Gw
                layer.bias -= self.learning_rate * layer.Gb


class Adam:
    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon 
        self.state = {}
        self.t = 0 

    def step(self, layers):
        self.t += 1

        for layer in layers:
            if not isinstance(layer, DenseLayer):
                continue

            if layer not in self.state:
                self.state[layer] = {
                    "m_w": np.zeros_like(layer.weights),
                    "v_w": np.zeros_like(layer.weights),
                    "m_b": np.zeros_like(layer.bias),
                    "v_b": np.zeros_like(layer.bias)
                }

            state = self.state[layer]

            state["m_w"] = (self.beta1 * state["m_w"] + (1 - self.beta1) * layer.Gw)
            state["v_w"] = (self.beta2 * state["v_w"] + (1 - self.beta2) * layer.Gw ** 2)

            state["m_b"] = (self.beta1 * state["m_b"] + (1 - self.beta1) * layer.Gb)
            state["v_b"] = (self.beta2 * state["v_b"] + (1 - self.beta2) * layer.Gb ** 2)

            m_w_hat = state["m_w"] / (1 - self.beta1 ** self.t)
            v_w_hat = state["v_w"] / (1 - self.beta2 ** self.t)

            m_b_hat = state["m_b"] / (1 - self.beta1 ** self.t)
            v_b_hat = state["v_b"] / (1 - self.beta2 ** self.t)

            layer.weights -= self.learning_rate * (m_w_hat / (np.sqrt(v_w_hat) + self.epsilon))
            layer.bias -= self.learning_rate * (m_b_hat / (np.sqrt(v_b_hat) + self.epsilon))
        

