import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
from src.training.prepare_data import fetch_stories,SOURCE


class TestStorySource(TestCase):
    def test_download_metadata_names_actual_source_and_default_is_preserved(self):
        text=('Once upon a time a child played in the garden. '*9).strip()
        payload=(text+'<|endoftext|>').encode()
        class Response:
            status=206
            headers={'Content-Range':f'bytes 0-{len(payload)-1}/{len(payload)}'}
            url='https://download.example/content'
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return payload
        for url in (None,'https://example.org/revision/TinyStoriesV2-GPT4-train.txt'):
            with self.subTest(url=url), tempfile.TemporaryDirectory() as directory:
                with patch('src.training.prepare_data.urllib.request.urlopen',return_value=Response()) as request:
                    path=Path(directory)/'stories.jsonl'
                    meta=fetch_stories(path,1,source_url=url)
                actual=url or SOURCE
                self.assertEqual(meta['source_url'],actual)
                self.assertEqual(meta['source_file'],actual.rsplit('/',1)[-1])
                self.assertTrue(request.call_args.args[0].full_url.startswith(actual))
                self.assertEqual(len(path.read_text(encoding='utf-8').splitlines()),1)
