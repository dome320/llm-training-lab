from __future__ import annotations


class CharacterTokenizer:
    def __init__(self, text: str) -> None:
        self.char_to_id = {} 
        self.id_to_char = {} 

        for c in text:

            if c not in self.char_to_id:
                idx = len(self.char_to_id)
                self.char_to_id[c] = idx 
                self.id_to_char[idx] = c 

        self.vocab_size = len(self.char_to_id) 
            

    def encode(self, text: str) -> list[int]:
        output = [] 
        for c in text:
            if c not in self.char_to_id:
                raise ValueError
            output.append(self.char_to_id[c])
        return output

    def decode(self, ids: list[int]) -> str:
        output = [] 
        for id in ids:
            if id not in self.id_to_char:
                raise ValueError
            output.append(self.id_to_char[id])
        return "".join(output) 
