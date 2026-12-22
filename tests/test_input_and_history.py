"""Software behavior checks; these tests do not assert model predictions."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import kindify_extras as X
from kindify_history import HistoryStore
import kindify_predict as P


class InputHandlingTests(unittest.TestCase):
    def test_arabic_only_input_routes_directly_and_emoji_is_preserved_for_transformer(self):
        arabic, kind = X.to_arabic("هذا تعليق عربي")
        self.assertEqual(arabic, "هذا تعليق عربي")
        self.assertIsNone(kind)
        self.assertIn("😊", X.preserve_emojis("هذا تعليق", "you 😊"))

    def test_arabic_dialect_and_context_inputs_are_accepted_for_model_routing(self):
        # Egyptian, Gulf, Levantine, Maghrebi and MSA. Acceptance is a routing check,
        # not a claim about the model's toxicity verdict.
        texts = [
            "انت مش فاهم حاجة", "وش هالكلام", "شو هالغبا", "نتا ما كتفهمش والو",
            "هذا تعليق باللغة العربية الفصحى", "انت مش غبي", "قالت له انه فاشل",
            "مش قصدي اهينك بس انت غبي", "يا بختك انك مش حاسس باللي بتعمله في الناس",
            "انت غبي 😊", "#تعليق @someone", "انت غبي https://example.com",
            "اهههههلا ومرحبببا", "غ.ب.ي", "ﻏﺒﻲ", "انت\u200bغبي",
        ]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(X.check_input(text)[0], "ok")

    def test_franco_and_code_switch_are_converted_before_classification(self):
        converted, kind = X.to_arabic("enta 8aby")
        self.assertEqual(kind, "Franco")
        self.assertIn("انت", converted)
        self.assertIn("غبي", converted)

        with patch.object(X, "_english_to_arabic", return_value="غبي") as translator:
            converted, kind = X.to_arabic("you are غبي")
        self.assertIn("English", kind)
        self.assertIn("غبي", converted)
        translator.assert_called_once()

    def test_mixed_english_and_franco_converts_each_run_separately(self):
        with patch.object(X, "_english_to_arabic", return_value="أنت") as translator:
            converted, kind = X.to_arabic("you are 8aby")
        self.assertEqual(kind, "English and Franco")
        self.assertIn("أنت", converted)
        self.assertIn("غبي", converted)
        translator.assert_called_once_with("you are")

    def test_translation_failure_is_explicit_and_does_not_return_as_arabic(self):
        with patch.object(X, "_english_to_arabic", side_effect=OSError("offline")):
            with self.assertRaises(X.TranslationError):
                X.to_arabic("you are kind")

    def test_unsupported_and_boundary_inputs(self):
        cases = {
            "": "empty", "   ": "empty", "12345": "unsupported", "!!!???...": "unsupported",
            "😀🔥❤️": "emoji_only", "https://example.com": "unsupported", "www.example.org/path": "unsupported",
            "@username": "unsupported", "aaaaaaa": "unsupported", "x": "unsupported",
            "a" * 2001: "too_long",
        }
        for text, expected in cases.items():
            with self.subTest(text=text[:25]):
                self.assertEqual(X.check_input(text)[0], expected)


class HistoryTests(unittest.TestCase):
    def test_persistence_and_newest_first_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = HistoryStore(Path(tmp) / "history.sqlite3")
            first = store.save("مرحبا", "مرحبا", None, "Safe", {"LR": {"toxic": False, "score": .2, "threshold": .5}})
            second = store.save("you are kind", "انت لطيف", "English", "Safe", {"MARBERTv2": {"toxic": False, "score": .1, "threshold": .8}})
            rows = store.list_runs()
            self.assertEqual([row["id"] for row in rows], [second, first])
            self.assertEqual(rows[0]["arabic_text"], "انت لطيف")
            self.assertEqual(rows[0]["results"]["MARBERTv2"]["score"], .1)
            reopened = HistoryStore(Path(tmp) / "history.sqlite3")
            self.assertEqual([row["id"] for row in reopened.list_runs()], [second, first])


class ArtifactHandlingTests(unittest.TestCase):
    def test_base_encoder_load_is_pinned_to_safetensors_conversion(self):
        import transformers

        bundle = {
            "marbert": P.BASE_ENCODER_ID,
            "max_length": 128,
            "prep": {},
            "word_vec": object(),
            "char_vec": object(),
            "marbert_scaler": object(),
            "models": {"LR": {"threshold": 0.5}, "SVM": {"threshold": 0.0}},
        }
        enc = Mock()
        enc.from_pretrained.return_value.to.return_value.float.return_value.eval.return_value = Mock()
        tok = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            import json

            override_path = Path(tmp) / "retraining" / "challenge" / "validation_thresholds.json"
            override_path.parent.mkdir(parents=True)
            override_path.write_text(json.dumps({"thresholds": {"LR": 0.4, "SVM": -0.2}}), encoding="utf-8")
            with patch("huggingface_hub.constants.HF_HUB_CACHE", tmp), \
                 patch.object(P, "MODEL_ROOT", Path(tmp)), \
                 patch.object(P.joblib, "load", return_value=bundle), \
                 patch.object(P, "FT_DIRS", [Path(tmp) / "no-j11", Path(tmp) / "no-s4"]), \
                 patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=tok) as tokenizer_load, \
                 patch.object(transformers.AutoModel, "from_pretrained") as encoder_load:
                encoder_load.return_value.to.return_value.float.return_value.eval.return_value = Mock()
                instance = P.Kindify()

        self.assertEqual(instance.thresholds, {"LR": 0.4, "SVM": -0.2})

        tokenizer_load.assert_called_once_with(P.BASE_ENCODER_ID, revision=P.BASE_TOKENIZER_REVISION)
        encoder_load.assert_called_once_with(
            P.BASE_ENCODER_ID, revision=P.BASE_ENCODER_REVISION, use_safetensors=True
        )

    def test_finetuned_checkpoint_thresholds_are_not_interchangeable(self):
        self.assertEqual(P.FT_THRESHOLDS["marbert_j11"], .8453049659729004)
        self.assertEqual(P.FT_THRESHOLDS["marbert_S4"], .7778909802436829)

    def test_missing_hybrid_artifact_is_a_clear_model_error(self):
        with patch.object(P, "MODEL_FILE", Path("missing-kindify-bundle.joblib")):
            with self.assertRaisesRegex(P.ModelArtifactError, "Hybrid model bundle not found"):
                P.Kindify()

    def test_probability_column_is_selected_by_positive_label(self):
        class ReversedClassOrder:
            classes_ = [1, 0]

        self.assertEqual(P._positive_column(ReversedClassOrder()), 0)
        with self.assertRaisesRegex(P.ModelArtifactError, "positive label 1"):
            P._positive_column(type("NoPositiveClass", (), {"classes_": [0, 2]})())


if __name__ == "__main__":
    unittest.main()
