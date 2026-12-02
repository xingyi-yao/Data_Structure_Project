import unittest
from src.training.audit_story_prompts import seen_openings,words


class TestStoryPromptIntegrity(unittest.TestCase):
    def test_prefix_matching_handles_normalization_and_nested_prompts(self):
        prompts=['Once there was a cat.','Once there was a cat named Tom.','A tiny dog.']
        seen=seen_openings(prompts,['ONCE, there was a cat named Tom. He ran.','A tiny dog played.'])
        self.assertEqual(seen,{words(p) for p in prompts})

    def test_matching_does_not_use_middle_sentences_as_openings(self):
        prompt='A little girl named Lily.'
        self.assertEqual(seen_openings([prompt],['One day, a little girl named Lily walked.']),set())
        with self.assertRaises(ValueError):
            seen_openings(['!'],['text'])
