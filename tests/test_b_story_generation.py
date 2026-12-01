import unittest
from src.training.story_generation import select_display, sentence_boundaries


class TestStoryDisplay(unittest.TestCase):
    def test_extend_to_first_complete_sentence(self):
        raw=' She ran home. She found her mother. Then'
        result=select_display(raw,raw[:20])
        self.assertEqual(result['displayed_text'],' She ran home. She found her mother.')
        self.assertTrue(raw.startswith(result['displayed_text']))

    def test_fallback_keeps_last_complete_sentence_and_raw_unchanged(self):
        raw=' She ran home. From that day on,'
        result=select_display(raw,raw[:24])
        self.assertEqual(result['displayed_text'],' She ran home.')
        self.assertEqual(result['stop_reason'],'last_complete_sentence_within_hard_budget')
        self.assertEqual(raw,' She ran home. From that day on,')

    def test_unfinished_quote_is_not_a_complete_dialogue(self):
        self.assertEqual(list(sentence_boundaries(' "Hello. More words')),[])
        self.assertEqual(list(sentence_boundaries(' "Hello." Next')), [9])

    def test_abbreviation_and_no_punctuation(self):
        self.assertEqual(list(sentence_boundaries(' Mr. Brown ran.')), [15])
        result=select_display(' still unfinished',' still')
        self.assertFalse(result['sentence_boundary_detected'])
        self.assertEqual(result['displayed_text'],' still unfinished')
