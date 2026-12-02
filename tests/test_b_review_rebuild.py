import gzip,json
from unittest import TestCase
from src.training.apply_story_review import reviewed_bytes


class TestReviewRebuild(TestCase):
    def test_applies_actual_matching_ids_and_deterministic_gzip(self):
        rows=[dict(id='a',text='story A'),dict(id='b',text='story B')]
        notes=[dict(id='b',decision='reject'),dict(id='not-in-subset',decision='reject')]
        first,removed=reviewed_bytes(rows,notes,'reject')
        second,_=reviewed_bytes(rows,notes,'reject')
        self.assertEqual(first,second);self.assertEqual(removed,1)
        self.assertEqual([json.loads(s) for s in gzip.decompress(first).decode().splitlines()],[rows[0]])
        with self.assertRaises(ValueError):reviewed_bytes(rows,notes+notes,'reject')
