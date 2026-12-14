class CharTokenizer:

    def __init__(self, chars):

        # 构建词表，预留未知字符
        self.chars = ["<UNK>"] + sorted(set(chars))

        # 字符到索引的映射
        self.stoi = {
            ch: i for i, ch in enumerate(self.chars)
        }

        # 索引到字符的映射
        self.itos = {
            i: ch for i, ch in enumerate(self.chars)
        }

        # 词表大小
        self.vocab_size = len(self.chars)

    def encode(self, text):

        # 将文本转换为 Token ID
        return [
            self.stoi.get(ch, 0) for ch in text
        ]

    def decode(self, ids):

        # 将 Token ID 还原为文本
        return "".join(
            self.itos[int(i)] for i in ids
        )