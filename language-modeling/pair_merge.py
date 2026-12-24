from __future__ import annotations


def build_vocab(text: str) -> dict[int, str]:

    vocab = {} 
    i = 0 

    for c in sorted(set(text)):
        vocab[i] = c 
        i += 1 

    return vocab 
    

def count_pairs(ids: list[int]) -> dict[tuple[int, int], int]:

    left = 0 
    freq = {} 

    for right in range(1,len(ids)):
        current = (ids[left], ids[right])
        freq[current] = freq.get(current, 0) + 1 
        left += 1

    return freq 


def merge_once(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:

    left = 0 
    output = [] 

    for right in range(1,len(ids)):
        if right <= left:
            continue
        elif (ids[left], ids[right]) == pair:
            output.append(new_id)
            left += 1 
        else:
            output.append(ids[left])
        left += 1 

    if left < len(ids):
        output.append(ids[left])

    return output 



def fit(text: str, limit: int) -> tuple[dict[int, str], list[tuple[tuple[int, int], int]]]:

    vocab = build_vocab(text) 
    char_to_id = {}

    for idx, char in vocab.items():
        char_to_id[char] = idx

    input = [] 

    for c in text:
        input.append(char_to_id[c])

    rules = []
    for i in range(limit):

        pairs = count_pairs(input) 

        if not pairs:
            break 

        pair = min(pairs, key=lambda p: (-pairs[p], p))

        idx = len(vocab)
        vocab[idx] = vocab[pair[0]] + vocab[pair[1]]

        rules.append(((pair), idx))

        input = merge_once(input, pair, idx)

    return (vocab, rules)


def encode(text: str, vocab: dict[int, str], rules: list) -> list[int]:

    char_to_id = {}

    for idx, char in vocab.items():
        if len(char) == 1:
            char_to_id[char] = idx

    input = [] 

    for c in text:
        if c not in char_to_id:
            raise ValueError(f"Unknown character: {c}")
        input.append(char_to_id[c])

    for rule, id in rules:
        input = merge_once(input, rule, id)

    return input
    


def decode(ids: list[int], vocab: dict[int, str]) -> str:

    output = "" 
    for id in ids:
        if id not in vocab:
            raise ValueError(f"Unknown ID: {id}")
        output += vocab[id]
    return output
