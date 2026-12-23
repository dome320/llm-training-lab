from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neural-network"))
from network import NeuralNetwork
from tokenizer import CharacterTokenizer
from data import one_hot
from train import train


def generate(model: NeuralNetwork, tokenizer: CharacterTokenizer, start: str, count: int) -> str:

    encoding = tokenizer.encode(start)
    output = start

    input = one_hot(encoding[0], tokenizer.vocab_size).reshape(1, -1)
    for i in range(count):
        scores = model.forward(input)
        next_id = int(scores.argmax())
        output += tokenizer.decode([next_id])
        input = one_hot(next_id, tokenizer.vocab_size).reshape(1, -1)

    return output




