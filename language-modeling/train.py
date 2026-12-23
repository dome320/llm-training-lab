from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neural-network"))
from network import NeuralNetwork
from tokenizer import CharacterTokenizer
from layers import DenseLayer
from losses import CrossEntropyLoss
from optimizers import SGD, Adam
from activations import ReLU
from data import prepare_dataset


def build_model(vocab_size: int) -> NeuralNetwork:
    network = NeuralNetwork() 
    network.add_layer(DenseLayer(vocab_size, 8))
    network.add_layer(ReLU())
    network.add_layer(DenseLayer(8, vocab_size))
    return network


def train(text: str, epochs: int) -> tuple[CharacterTokenizer, NeuralNetwork, list[float]]:

    tokenizer = CharacterTokenizer(text)
    vocab_size = tokenizer.vocab_size
    dataset = prepare_dataset(tokenizer.encode(text), vocab_size)
    network = build_model(vocab_size)
    loss = CrossEntropyLoss()
    history = []
    optimizer = Adam() 

    def report(label):
        average_loss = loss.forward(network.forward(dataset[0]), dataset[1])
        print(label, average_loss)

    report("before")
    for epoch in range(epochs):

        inputs = dataset[0]
        targets = dataset[1]

        i = 0
        t = 0
        while(i < len(inputs)):

            result = network.forward(inputs[i:i + 1])
            l = loss.forward(result, targets[t:t + 1])
            history.append(float(l))
            l = loss.backward()
            network.backward(l)
            optimizer.step(network.layers)

            i += 1
            t += 1
    report("after")
    return (tokenizer, network, history)







        
