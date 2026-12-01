"""文档构建期间复用重复词段的编码；不跨文档合并，不改Tokenizer实现。"""
from src.tokenizer import BPETokenizer
from src.tokenizer.bpe_tokenizer import _PIECES


def make_document_encoder(tokenizer):
    if type(tokenizer) is not BPETokenizer:
        return tokenizer.encode
    memo={}
    def encode(text):
        result=[]
        for piece in _PIECES.findall(text):
            if piece not in memo:
                memo[piece]=tuple(tokenizer.encode(piece))
            result.extend(memo[piece])
        return result
    return encode
