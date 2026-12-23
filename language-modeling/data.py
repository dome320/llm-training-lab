from __future__ import annotations
import numpy as np


def create_pairs(ids: list[int]) -> tuple[list[int], list[int]]:
    return (ids[0:len(ids)-1], ids[1:])


def one_hot(token_id: int, vocab_size: int) -> np.ndarray:

    if not 0 <= token_id < vocab_size:
        raise ValueError("token_id out of range")

    output = np.zeros((vocab_size))
    output[token_id] = 1
    return output


def prepare_dataset(ids: list[int], vocab_size: int) -> tuple[np.ndarray, np.ndarray]:

    num_pairs = max(len(ids) - 1, 0)
    inputs = np.zeros((num_pairs, vocab_size))
    targets = np.zeros((num_pairs, vocab_size))

    for row, id in enumerate(create_pairs(ids)[0]):
        inputs[row] = one_hot(id, vocab_size)

    for row, id in enumerate(create_pairs(ids)[1]):
        targets[row] = one_hot(id, vocab_size)

    return inputs, targets
