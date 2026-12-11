"""Offline tests for parsing the generation-parameter line of infotext metadata."""

import time
import unittest

from modules import infotext


class TestInfotextParams(unittest.TestCase):
    def test_clip_skip_key_round_trips(self):
        params = infotext.parse('a cat\nSteps: 24, Size: 640x448, CFG scale: 4.5, CLiP-skip: 2, App: SD.Next')
        self.assertEqual(params.get('CLiP-skip'), 2)
        self.assertNotIn('skip', params)
        self.assertEqual((params['Steps'], params['Size-1'], params['Size-2'], params['CFG scale'], params['App']), (24, 640, 448, 4.5, 'SD.Next'))

    def test_plain_skip_key_stays_separate(self):
        params = infotext.parse('a cat\nSteps: 24, skip: 7, CLiP-skip: 2')
        self.assertEqual((params.get('skip'), params.get('CLiP-skip')), (7, 2))

    def test_hyphenated_key_after_quoted_value(self):
        params = infotext.parse('a cat\nSteps: 24, Sampler: euler-a, Image CFG scale: 4.5, Comment: "sd-next-v2, other-key: 5", other-key: x-y: z')
        self.assertEqual((params['Sampler'], params['Image CFG scale'], params['Comment']), ('euler-a', 4.5, 'sd-next-v2, other-key: 5'))
        self.assertEqual(params.get('other-key'), 'x-y: z')

    def test_long_key_runs_stay_linear(self):
        for separator in (' ', '-'):
            with self.subTest(separator=separator):
                text = ('word' + separator) * 20000 + 'tail'
                start = time.process_time()
                self.assertEqual(infotext.re_param.findall(text), [])
                self.assertLess(time.process_time() - start, 1.0)


if __name__ == '__main__':
    unittest.main()
