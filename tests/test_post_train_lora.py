from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import post_train_inkling_lora as lora


class TestPostTrainLora(unittest.TestCase):
    def test_completion_only_loss_masks_prompt_tokens(self) -> None:
        ids = [10, 20, 30, 40, 50]
        labels = lora.build_completion_labels(ids, prompt_len=3)
        self.assertEqual(labels, [-100, -100, -100, 40, 50])

    def test_trust_remote_code_defaults_false_and_requires_revision(self) -> None:
        import sys
        import types
        from unittest import mock

        fake_torch = types.ModuleType("torch")
        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = object
        fake_peft.get_peft_model = lambda m, c: m
        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoModelForCausalLM = object
        fake_tf.AutoTokenizer = object
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "peft": fake_peft, "transformers": fake_tf}):
            with self.assertRaises(ValueError):
                lora.run_local_lora(Path("x"), Path("y"), 1, 8, trust_remote_code=True, revision=None)

    def test_export_tinker_uses_relative_manifest_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr = root / "train.jsonl"
            va = root / "val.jsonl"
            out = root / "out"
            row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
            tr.write_text(json.dumps(row) + "\n", encoding="utf-8")
            va.write_text(json.dumps(row) + "\n", encoding="utf-8")
            manifest_path = lora.export_tinker_format(tr, va, out)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["train_file"], "tinker_glacier_sft_train.jsonl")
            self.assertEqual(manifest["val_file"], "tinker_glacier_sft_val.jsonl")
            self.assertFalse(Path(manifest["train_file"]).is_absolute())
            self.assertFalse(Path(manifest["val_file"]).is_absolute())


if __name__ == "__main__":
    unittest.main()
