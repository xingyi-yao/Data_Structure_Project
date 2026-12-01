import random
import unittest
import gzip
import tempfile
import json
from pathlib import Path
from src.tokenizer import BPETokenizer
from src.training.bpe_preparation import train_incremental_bpe
from src.training.document_encoding import make_document_encoder
from src.training.prepare_data import read_jsonl


class TestIncrementalBPE(unittest.TestCase):
    def test_matches_reference_rules_and_encodings(self):
        cases=['aaaa aaaa aa abab abba', 'cat cat bat bat mat mat!\ncat?',
               '小猫 小猫 小狗，abc ABC abc 123！', 'ab ac ad ab ac ad',
               'hello\n\nhello   world world', 'a']
        rng=random.Random(42)
        for _ in range(12):
            cases.append(' '.join(''.join(rng.choices('abcde',k=rng.randint(1,12))) for _ in range(40)))
        for text in cases:
            for frequency in (1,2,4):
                with self.subTest(text=text[:20],frequency=frequency):
                    size=len(set(text))+25
                    reference=BPETokenizer(text,size,frequency)
                    fast,_=train_incremental_bpe(text,size,frequency)
                    self.assertEqual(fast.to_dict(),reference.to_dict())
                    self.assertEqual(fast.encode(text),reference.encode(text))
                    self.assertEqual(fast.decode(fast.encode(text)),text)

    def test_rejects_invalid_inputs(self):
        for text,size,frequency in [('',3,2),('abc',2,2),('abc',8,0)]:
            with self.assertRaises(ValueError):
                train_incremental_bpe(text,size,frequency)

    def test_cached_document_encoding_matches_reference_without_crossing_boundaries(self):
        texts=['ab ab abb!\n\nAB?','ab','abb','ab ab','AB?  ab','小猫 小猫！']
        tokenizer=BPETokenizer('\n'.join(texts),80)
        encode=make_document_encoder(tokenizer)
        for text in texts+list(reversed(texts)):
            self.assertEqual(encode(text),tokenizer.encode(text))
        self.assertEqual(encode('ab')+encode('abb'),tokenizer.encode('ab')+tokenizer.encode('abb'))

    def test_gzip_jsonl_retains_identical_records(self):
        rows=[{'id':'1','text':'hello\nworld'},{'id':'2','text':'中文'}]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'train.jsonl.gz'
            with gzip.open(path,'wt',encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            self.assertEqual(read_jsonl(path),rows)
