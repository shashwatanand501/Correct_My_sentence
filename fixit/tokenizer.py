
import json


class CharTokenizer:

    PAD = "<PAD>"
    BOS = "<BOS>"
    EOS = "<EOS>"
    UNK = "<UNK>"

    SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]

    def __init__(self, vocabulary):

        # Add special tokens before normal characters
        characters = sorted(set(vocabulary) - set(self.SPECIAL_TOKENS))
        self.vocabulary = self.SPECIAL_TOKENS + characters

        # Create mappings
        self.stoi = {}
        self.itos = {}

        for index, char in enumerate(self.vocabulary):
            self.stoi[char] = index
            self.itos[index] = char

        # Store special token IDs
        self.pad_id = self.stoi[self.PAD]
        self.bos_id = self.stoi[self.BOS]
        self.eos_id = self.stoi[self.EOS]
        self.unk_id = self.stoi[self.UNK]

    def encode(self, sentence, add_special_tokens=True):

        encoded = []

        for char in sentence:
            token_id = self.stoi.get(char, self.unk_id)
            encoded.append(token_id)

        # Add beginning and ending tokens
        if add_special_tokens:
            encoded = [self.bos_id] + encoded + [self.eos_id]

        return encoded

    def decode(self, encoded):

        decoded = ""

        for token_id in encoded:

            # Stop at EOS
            if token_id == self.eos_id:
                break

            # Ignore padding and beginning tokens
            if token_id == self.pad_id or token_id == self.bos_id:
                continue

            decoded += self.itos[token_id]

        return decoded

    def save(self, path):

        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.vocabulary, file, ensure_ascii=False)

    @classmethod
    def load(cls, path):

        with open(path, "r", encoding="utf-8") as file:
            vocabulary = json.load(file)

        return cls(vocabulary)


if __name__ == "__main__":

    from fixit.evaluate import load_rows

    rows = load_rows("data/processed/splits/train.csv")

    # Step 1: Build vocabulary from training data
    vocabulary = set()

    for row in rows:
        vocabulary.update(row["wrong"])
        vocabulary.update(row["right"])

    # Step 2: Create tokenizer
    tokenizer = CharTokenizer(vocabulary)

    print("Vocabulary size:", len(tokenizer.vocabulary))

    print("\nSpecial token IDs:")
    print("PAD:", tokenizer.pad_id)
    print("BOS:", tokenizer.bos_id)
    print("EOS:", tokenizer.eos_id)
    print("UNK:", tokenizer.unk_id)

    # Step 3: Test encoding and decoding
    sentence = rows[0]["wrong"]

    encoded = tokenizer.encode(sentence)
    decoded = tokenizer.decode(encoded)

    print("\nOriginal:", sentence)
    print("Encoded:", encoded)
    print("Decoded:", decoded)
    print("Match:", sentence == decoded)

    # Step 4: Test unknown character
    test_sentence = "café"

    test_encoded = tokenizer.encode(test_sentence)

    print("\nUnknown character test:")
    print("Sentence:", test_sentence)
    print("Encoded:", test_encoded)
    print("Decoded:", tokenizer.decode(test_encoded))

    # Step 5: Save and load
    tokenizer.save("data/processed/vocab.json")

    loaded_tokenizer = CharTokenizer.load(
        "data/processed/vocab.json"
    )

    print("\nLoaded tokenizer test:")
    print("Match:", tokenizer.stoi == loaded_tokenizer.stoi)
