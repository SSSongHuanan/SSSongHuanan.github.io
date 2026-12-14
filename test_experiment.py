import unittest
import math

from experiment import (Index, SEEDS, evaluate, fuse, make_corrector, perturb,
                        tokenize, trigrams)


class Tests(unittest.TestCase):
    def test_index(self):
        index = Index({"c": ["gum"], "b": ["tea"], "a": ["tea"]}, iter)
        self.assertEqual(index.search(["tea", "tea"]), ["a", "b"])
        self.assertEqual(index.search(["tulip"]), [])
        self.assertAlmostEqual(index.weights["gum"][1][0], math.log(1 + 2.5 / 1.5))
        self.assertEqual(list(trigrams(tokenize("Tea! B"))), ["^te", "tea", "ea$", "^b$"])

    def test_labels(self):
        actual = evaluate(["c", "x", "b"], {"a": 2, "b": 1, "c": 1})
        self.assertAlmostEqual(actual[0], 1.5 / (2.5 + 1 / math.log2(3)))
        self.assertAlmostEqual(actual[1], 2 / 3)
        self.assertEqual(evaluate([], {"a": 1}), (0, 0))
        self.assertEqual(fuse(["a", "b"], ["c", "b"]), ["b", "a", "c"])

    def test_noise(self):
        tokens = ["tea", "ababa", "treatments", "x1234"]
        for s in SEEDS:
            a, i = perturb(tokens, "x", "1", "delete", s)
            b, j = perturb(tokens, "x", "1", "swap", s)
            self.assertEqual(i, j)
            self.assertIn(i, [1, 2])
            self.assertEqual(len(tokens[i]) - len(a[i]), 1)
            self.assertEqual(sorted(tokens[i]), sorted(b[i]))
            self.assertNotEqual(tokens, b)
        self.assertIsNone(perturb(["aaa", "11111"], "x", "1", "swap", 11)[1])

    def test_correction(self):
        corr = make_corrector({"heart": 12, "heard": 10, "ears": 1})
        self.assertEqual([corr(t) for t in ["hearr", "hart", "haert", "heartt"]], ["heart"] * 4)
        self.assertEqual([corr(t) for t in ["heard", "ear", "h3art"]], ["heard", "ear", "h3art"])


if __name__ == "__main__":
    unittest.main()
