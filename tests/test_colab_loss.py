import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch


class TrainingTests(unittest.TestCase):
    def test_loss_branches(self):
        nb = Path(__file__).resolve().parents[1] / "retraining/Kindify_Final_Retraining_Colab.ipynb"
        cells = json.loads(nb.read_text(encoding="utf8"))["cells"]
        trees = [ast.parse("".join(c["source"])) for c in cells if c["cell_type"] == "code"]
        cls = next(n for tree in trees for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WeightedTrainer")
        scope = {"Trainer": object, "torch": torch}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(nb), "exec"), scope)
        logits = torch.tensor([[0., 1.], [2., 1.]], requires_grad=True)
        y = torch.tensor([0, 1])
        for weights in (None, torch.tensor([1., 2.])):
            trainer = scope["WeightedTrainer"](class_weights=weights)
            loss = trainer.compute_loss(lambda: SimpleNamespace(logits=logits), {"labels": y.byte()})
            torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, y, weight=weights))
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
