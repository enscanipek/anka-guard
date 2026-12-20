"""Offline integration checks for PyTorch causal models from Transformers."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from anka_guard import AnkaGuard, AnkaV3, TrainingExample


class OptionalImportTest(unittest.TestCase):
    def test_base_api_imports_without_transformers(self):
        src = Path(__file__).resolve().parents[1] / "src"
        subprocess.run(
            [sys.executable, "-I", "-S", "-c",
             "import importlib.util, sys; sys.path.insert(0, sys.argv[1]); "
             "assert importlib.util.find_spec('transformers') is None; "
             "from anka_guard import AnkaGuard, AnkaV3, TrainingExample; "
             "assert AnkaGuard.from_preset('anka-v3').adjusted_lr(2e-5) == 1e-5; "
             "assert 'transformers' not in sys.modules", str(src)],
            check=True,
        )


_HAS_HF = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))
if _HAS_HF:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM, GPT2Config, Qwen2Config, Qwen2ForCausalLM


EOS = 2
SHORT = TrainingExample([11, EOS, EOS], ["prompt", "synthetic", "pad"])
LONG = TrainingExample([14, 15, 31, 40, EOS], ["prompt", "prompt", "synthetic", "synthetic", "synthetic"])
HUMAN = TrainingExample([12, 43, EOS], ["prompt", "human", "human"])
MIXED = TrainingExample([17, 32, 46, EOS], ["prompt", "human", "synthetic", "synthetic"])


def qwen_config(vocab_size=128):
    return Qwen2Config(
        vocab_size=vocab_size, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
        bos_token_id=1, eos_token_id=EOS, pad_token_id=EOS,
        use_cache=False, attn_implementation="eager",
    )


def manual_update(student, teacher, optimizer, batches, selected, probability):
    """Use PyTorch directly, deriving positions and masks from explicit source tags."""
    student.train()
    if teacher is not None:
        teacher.eval()
    optimizer.zero_grad()
    ce_sum = kl_sum = weighted_sum = loss_sum = 0.0
    count = sum(
        prev != "pad" and source in ("human", "synthetic")
        for examples in batches for example in examples
        for prev, source in zip(example.sources, example.sources[1:])
    )
    scale = 1 / count
    for slot, examples in enumerate(batches):
        if not examples:
            continue
        width = max(len(example.tokens) for example in examples)
        ids = torch.full((len(examples), width), EOS, dtype=torch.long)
        attention = torch.zeros_like(ids, dtype=torch.bool)
        ce_labels = torch.full((len(examples), width - 1), -100, dtype=torch.long)
        kl_positions = []
        for row, example in enumerate(examples):
            for position, (token, kind) in enumerate(zip(example.tokens, example.sources)):
                ids[row, position] = token
                attention[row, position] = kind != "pad"
                if position == 0 or example.sources[position - 1] == "pad":
                    continue
                if kind in ("human", "synthetic"):
                    ce_labels[row, position - 1] = token
                if kind == "synthetic" and slot in selected:
                    kl_positions.append((row, position - 1))

        logits = student(input_ids=ids, attention_mask=attention, use_cache=False).logits
        rows, times = torch.where(ce_labels != -100)
        ce = F.cross_entropy(logits[rows, times], ce_labels[rows, times], reduction="sum")
        kl = torch.zeros(())
        if kl_positions:
            with torch.no_grad():
                teacher_logits = teacher(input_ids=ids, attention_mask=attention, use_cache=False).logits
            rows, times = zip(*kl_positions)
            kl = F.kl_div(
                logits[rows, times].log_softmax(-1),
                teacher_logits[rows, times].log_softmax(-1),
                reduction="sum", log_target=True,
            )

        weighted = kl * (scale * (0.25 / probability)) if probability else kl
        loss = ce * scale + weighted
        # Match accumulation order so AdamW does not amplify near-zero
        # gradient differences from reversing the microbatch backward order.
        loss.backward()
        ce_sum += ce.detach().item()
        kl_sum += kl.detach().item()
        weighted_sum += weighted.detach().item()
        loss_sum += loss.detach().item()
    optimizer.step()
    return ce_sum / count, kl_sum, weighted_sum, loss_sum


def max_difference(actual, expected, *, gradients=False):
    return max(
        ((left.grad - right.grad) if gradients else (left - right)).detach().abs().max().item()
        for left, right in zip(actual.parameters(), expected.parameters())
    )


@unittest.skipUnless(_HAS_HF, "requires the optional hf extra")
class TransformersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.previous_threads)

    def setUp(self):
        torch.manual_seed(2307)

    def check_updates(self, student, batches, *, mode="reference", rate=1.0, historical=False, steps=3):
        teacher = deepcopy(student)
        reference = deepcopy(student)
        reference_teacher = deepcopy(teacher)
        self.assertTrue(all(
            a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
            for a, b in zip(student.parameters(), teacher.parameters())
        ))
        initial_teacher = [p.detach().clone() for p in teacher.parameters()]
        guard = (
            AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=EOS)
            if historical else AnkaGuard(teacher=teacher, teacher_sampling=rate, mode=mode, pad_token_id=EOS)
        )
        self.assertEqual(guard.adjusted_lr(2e-5), 1e-5)
        optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(0.02))
        expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
        student_calls, teacher_calls = [], []
        def record(calls):
            def hook(module, args, kwargs, output):
                calls.append((module.training, torch.is_grad_enabled(), kwargs, output.loss,
                              output.past_key_values, output.logits.requires_grad))
            return hook
        handle = student.register_forward_hook(record(student_calls), with_kwargs=True)
        self.addCleanup(handle.remove)
        handle = teacher.register_forward_hook(record(teacher_calls), with_kwargs=True)
        self.addCleanup(handle.remove)

        max_errors = [0.0] * 7
        for step in range(steps):
            selected = {AnkaV3().teacher_slot(step)} if historical else (
                set(range(len(batches))) if rate else set()
            )
            teacher_calls.clear()
            student_calls.clear()
            actual = guard.train_step(student=student, optimizer=optimizer, microbatches=batches)
            expected = manual_update(reference, reference_teacher, expected_optimizer, batches, selected, rate)
            actual_losses = (actual.ce_loss, actual.kl_sum, actual.weighted_kl_loss, actual.loss)
            teacher_change = max(
                (p.detach() - start).abs().max().item() for p, start in zip(teacher.parameters(), initial_teacher)
            )
            errors = [
                *(abs(a - b) for a, b in zip(actual_losses, expected)),
                max_difference(student, reference, gradients=True), max_difference(student, reference),
                teacher_change,
            ]
            max_errors = [max(a, b) for a, b in zip(max_errors, errors)]
            # FP32 reductions and the independent KL primitive can differ by a few ulps.
            tolerance = 8 * torch.finfo(torch.float32).eps
            torch.testing.assert_close(
                torch.tensor(actual_losses, dtype=torch.float64), torch.tensor(expected, dtype=torch.float64),
                atol=tolerance, rtol=tolerance,
            )
            for label, error in zip(("gradient", "parameter"), errors[4:6]):
                self.assertLessEqual(error, tolerance, f"{label} at update {step}")
            self.assertEqual(teacher_change, 0.0)
            self.assertEqual(optimizer.param_groups[0]["lr"], 0.01)
            self.assertEqual(actual.selected_teacher_slots, tuple(sorted(selected)))
            expected_calls = sum(
                any(prev != "pad" and source == "synthetic"
                    for example in batches[slot]
                    for prev, source in zip(example.sources, example.sources[1:]))
                for slot in selected
            )
            self.assertEqual(len(teacher_calls), expected_calls)
            self.assertEqual(actual.teacher_calls, expected_calls)
            for training, enabled, kwargs, internal_loss, cache, differentiable in student_calls + teacher_calls:
                self.assertIs(kwargs["use_cache"], False)
                self.assertNotIn("labels", kwargs)
                self.assertEqual(kwargs["attention_mask"].dtype, torch.bool)
                self.assertIsNone(internal_loss)
                self.assertIsNone(cache)
                self.assertEqual((training, enabled, differentiable), (training,) * 3)
            self.assertTrue(all(call[0] for call in student_calls))
            self.assertTrue(all(not call[0] for call in teacher_calls))
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            self.assertGreater(max_difference(student, teacher), 0.0)
            if step == 0:
                self.assertLessEqual(abs(actual.kl_sum), tolerance)
            elif rate:
                self.assertGreater(actual.kl_sum, 1e-6)
            if not rate:
                self.assertEqual(actual.kl_sum, 0)
        print(f"\n{student.config.model_type}/{mode}/{rate:g} max abs: "
              + ", ".join(f"{key}={value:.9g}" for key, value in zip(
                  ("CE", "KL sum", "weighted KL", "loss", "gradient", "parameter", "teacher"), max_errors
              )))
        return student_calls

    def test_qwen_standard_ce_variable_length_eos_and_prompt_masks(self):
        model = Qwen2ForCausalLM(qwen_config())
        calls = self.check_updates(model, [[SHORT, LONG], [SHORT]], rate=0.0, steps=2)
        kwargs = calls[0][2]
        self.assertEqual(kwargs["input_ids"][0].tolist(), [11, EOS, EOS, EOS, EOS])
        self.assertEqual(kwargs["attention_mask"][0].tolist(), [True, True, False, False, False])

    def test_qwen_left_padding_against_manual_shifted_loss(self):
        left = TrainingExample([EOS, 11, 31, EOS], ["pad", "synthetic", "synthetic", "synthetic"])
        self.check_updates(Qwen2ForCausalLM(qwen_config()), [[left, SHORT]], steps=2)

    def test_qwen_reference_preset_uses_one_of_eight_slots(self):
        model = Qwen2ForCausalLM(qwen_config())
        self.check_updates(
            model, [[SHORT, LONG], [], [LONG], [], [LONG, SHORT], [SHORT], [], []],
            rate=0.125, historical=True,
        )

    def test_qwen_experimental_hybrid_full_coverage(self):
        model = Qwen2ForCausalLM(qwen_config())
        self.check_updates(model, [[MIXED, LONG], [HUMAN], [SHORT]], mode="hybrid")

    def test_vocab_size_mismatch_reports_actual_dimensions(self):
        student = Qwen2ForCausalLM(qwen_config())
        teacher = Qwen2ForCausalLM(qwen_config(129))
        guard = AnkaGuard(teacher=teacher, pad_token_id=EOS)
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        with self.assertRaisesRegex(ValueError, "teacher logits vocabulary size 129.*student logits vocabulary size 128"):
            guard.train_step(student=student, optimizer=optimizer, batch=[SHORT])
        self.assertEqual(guard.next_group_id, 0)

    def test_qwen_safetensors_auto_model_round_trip_and_checkpoint_resume(self):
        student = Qwen2ForCausalLM(qwen_config())
        teacher = deepcopy(student)
        guard = AnkaGuard(teacher=teacher, teacher_sampling=0.5, pad_token_id=EOS)
        optimizer = torch.optim.AdamW(student.parameters(), lr=0.01)
        batches = [[SHORT], [LONG, SHORT]]
        guard.train_step(student=student, optimizer=optimizer, microbatches=batches)
        with tempfile.TemporaryDirectory() as directory:
            student.save_pretrained(directory, safe_serialization=True)
            self.assertTrue((Path(directory) / "model.safetensors").is_file())
            self.assertFalse((Path(directory) / "pytorch_model.bin").exists())
            loaded = AutoModelForCausalLM.from_pretrained(
                directory, local_files_only=True, use_safetensors=True, attn_implementation="eager",
            )
            student.eval()
            with torch.no_grad():
                inputs = dict(input_ids=torch.tensor([[11, 31, EOS]]), attention_mask=torch.ones((1, 3)))
                torch.testing.assert_close(
                    loaded(**inputs).logits, student(**inputs).logits, atol=0, rtol=0,
                )
        resumed = AnkaGuard(teacher=deepcopy(teacher), teacher_sampling=0.5, pad_token_id=EOS)
        state = guard.state_dict()
        state["package_version"] = "0.1.0.dev5"
        resumed.load_state_dict(state)
        loaded_optimizer = torch.optim.AdamW(loaded.parameters(), lr=0.01)
        loaded_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
        expected = guard.train_step(student=student, optimizer=optimizer, microbatches=batches)
        actual = resumed.train_step(student=loaded, optimizer=loaded_optimizer, microbatches=batches)
        self.assertEqual(actual, expected)
        self.assertEqual(max_difference(loaded, student), 0.0)

    def test_gpt2_model_output_and_nonsecond_attention_mask(self):
        config = GPT2Config(
            vocab_size=128, n_positions=128, n_embd=32, n_layer=1, n_head=4,
            resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, use_cache=True,
            eos_token_id=EOS, pad_token_id=EOS, attn_implementation="eager",
        )
        model = AutoModelForCausalLM.from_config(config)
        self.check_updates(model, [[LONG, SHORT], [SHORT]], steps=2)
        self.assertTrue(model.config.use_cache)


if __name__ == "__main__":
    unittest.main()
