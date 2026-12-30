"""A code token's attention must stay with the source bytes it covers."""
import unittest

import numpy as np

from tools.ds4.spotlight import attribution


class LineAttribution(unittest.TestCase):
    def test_split_codepoint_and_shared_line_breaks(self):
        # The two bytes of é fall in different tokens. The second token
        # also includes CRLF, a blank line, and one byte on the final line.
        lines, weights = attribution({'source': 'é\r\n\nx=0', 'lengths': [1, 5, 2]})
        self.assertEqual(lines, ['é\r\n', '\n', 'x=0'])
        np.testing.assert_allclose(weights, [[1, 0, 0], [.6, .2, .2], [0, 0, 1]])

    def test_truncated_or_empty_token_is_not_ranked(self):
        for lengths in ([1, 1], [0, 3], [-1, 4]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                attribution({'source': 'abc', 'lengths': lengths})
