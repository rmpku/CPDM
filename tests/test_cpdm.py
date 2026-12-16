"""Unit tests for CPDM Metric Eqs. (2)-(6) and manifest integrity checks."""
import pathlib
import sys
import tempfile
import unittest

import torch

CODE_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from cpdm import metric as cm


class TestCPDM(unittest.TestCase):
    def test_semantic_squared_l2(self):
        x = torch.tensor([[2.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        y = torch.tensor([[1.0, 0.0], [0.0, 3.0], [-1.0, 0.0]])
        # Unit vectors: identical -> 0, orthogonal -> 2, opposite -> 4
        torch.testing.assert_close(cm.semantic_loss(x, y), torch.tensor([0.0, 2.0, 4.0]))
        with self.assertRaises(ValueError):
            cm.semantic_loss(x, y * 0)

    def test_gram_and_frobenius_sum(self):
        x = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])
        ref = torch.tensor([[[5.0, 11.0], [11.0, 25.0]]]) / 4.0
        torch.testing.assert_close(cm.gram(x), ref)
        torch.testing.assert_close(cm.layer_loss(x, x * 0), ref.square().sum(dim=(1, 2)))

    def test_weights_sum(self):
        torch.testing.assert_close(
            cm.style_loss(torch.eye(4)), torch.tensor([0.5, 0.1, 60000.0, 40.0])
        )
        torch.testing.assert_close(cm.style_loss(torch.ones(1, 4)), torch.tensor([60040.6]))

    def test_similarity_clipping(self):
        x = torch.tensor([0.0, 1.0, 25.5, 50.0, 60.0])
        torch.testing.assert_close(
            cm.similarity(x, torch.ones(5)), torch.tensor([1.0, 1.0, 0.75, 0.0, 0.0])
        )
        with self.assertRaises(ValueError):
            cm.similarity(x, x[:1])

    def test_pair_isolation(self):
        x = torch.rand(2, 3, 5, 5)
        y = x.clone()
        y[0] *= 2
        z = cm.layer_loss(x, y)
        self.assertTrue(z[0] > 0 and z[1] == 0)

    def test_manifest_hash(self):
        from evaluate_pairs import load_pairs

        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "manifest.csv"
            p.write_text(
                "name,reference,generated,ref_sha256,gen_sha256\na,manifest.csv,manifest.csv,bad,bad\n"
            )
            with self.assertRaises(ValueError):
                load_pairs(p)


if __name__ == "__main__":
    unittest.main()
