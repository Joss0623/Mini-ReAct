import json
import unittest

from minireact import Agent, Tools
from minireact.demo import action
from minireact.rl.data import expert_data
from minireact.rl.protocol import causal_example, chat_messages, parse_action
from minireact.rl.reward import score
from minireact.rl.tasks import Expert, SnapshotTools, tasks, run_episode
from minireact.client import ClientError


class RLTests(unittest.TestCase):
    def test_all_expert_episodes_use_real_agent_and_tools(self):
        for split in ["train", "dev", "test"]:
            for task in tasks(split):
                with self.subTest(task=task.id):
                    result = run_episode(Expert(task), task)
                    self.assertTrue(score(task, result).success)
                    self.assertEqual(result.mode, "scripted_expert")
                    self.assertGreater(result.tool_calls, 0)

    def test_splits_and_supervision_exclude_test(self):
        pools = [{t.id for t in tasks(s)} for s in ["train", "dev", "test"]]
        self.assertFalse(pools[0] & pools[1] or pools[0] & pools[2] or pools[1] & pools[2])
        rows = expert_data()
        self.assertEqual(len(rows), 180)
        self.assertTrue(all(r["split"] == "train" and r["task_id"] in pools[0] for r in rows))

    def test_correct_answer_without_execution_does_not_win(self):
        task = tasks("train")[0]
        class Cheat:
            def complete(self, *args, **kwargs):
                return {"content": str(task.answer)}
        reward = score(task, run_episode(Cheat(), task))
        self.assertTrue(reward.correct_answer)
        self.assertFalse(reward.success)
        self.assertTrue(reward.false_finish)
        self.assertLess(reward.total, 0)

    def test_source_and_numeric_bag_do_not_pass(self):
        task = next(t for t in tasks("test") if t.person)
        result = run_episode(Expert(task), task)
        result.answer = str(task.answer)
        self.assertFalse(score(task, result).success)
        result.answer = f"1 2 {task.answer} {Tools.page_url(task.person)}"
        self.assertFalse(score(task, result).success)

    def test_fresh_environment_and_error_recovery(self):
        task = next(t for t in tasks("test") if t.family == "error_recovery")
        for _ in range(2):
            result = run_episode(Expert(task), task)
            self.assertTrue(score(task, result).success)
            self.assertEqual(result.tool_errors, 1)
            self.assertEqual(result.tool_calls, 2)

    def test_wire_format_is_strict_and_preserves_tool_protocol(self):
        message = parse_action('{"tool":"calculator","arguments":{"expression":"6*7"}}', "test")
        self.assertEqual(message["tool_calls"][0]["id"], "test")
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]), {"expression":"6*7"})
        for bad in ['[]', '{}', '{"final":""}', '{"final":"2","tool":"calculator"}', 'prefix {"final":"2"}']:
            with self.subTest(bad=bad), self.assertRaises(ClientError):
                parse_action(bad, "x")

    def test_observation_is_context_not_a_supervised_target(self):
        class Tokenizer:
            eos_token_id = 999
            def apply_chat_template(self, messages, **kwargs):
                self.text = json.dumps(messages)
                return list(range(len(self.text)))
            def encode(self, text, **kwargs):
                return [ord(c) for c in text]
        messages = [{"role":"user","content":"calculate"}, action("calculator", expression="6*7"),
                    {"role":"tool","content":'{"ok":true,"result":42}'}]
        tok = Tokenizer()
        e = causal_example(tok, chat_messages(messages, Tools.schemas), '{"final":"42"}')
        self.assertIn('TOOL OBSERVATION', tok.text)
        self.assertTrue(all(x == -100 for x in e["labels"][:e["prompt_length"]]))
        self.assertEqual(e["labels"][e["prompt_length"]:], e["input_ids"][e["prompt_length"]:])


try:
    import torch
    import transformers
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Optional training extra not installed")
class ObjectiveTests(unittest.TestCase):
    def test_action_logps_select_only_new_action_tokens(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from minireact.rl.model import action_logps
        torch.manual_seed(1)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
                intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=2)).eval()
        decision = {"prompt_ids": [1, 2, 3], "output_ids": [4, 5]}
        actual = action_logps(model, decision)
        logits = model(torch.tensor([[1,2,3,4,5]])).logits[0, 2:4].log_softmax(-1)
        expected = logits.gather(-1, torch.tensor([[4], [5]])).squeeze(-1)
        self.assertEqual(actual.numel(), 2)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_zero_scalar_surrogate_can_have_nonzero_gradient(self):
        from minireact.rl.model import clipped_objective
        new = torch.tensor([-.5, -.5], requires_grad=True)
        old, ref = new.detach().clone(), new.detach().clone()
        advantage = torch.tensor([1., -1.])
        loss, kl, _ = clipped_objective(new, old, ref, advantage)
        self.assertAlmostEqual(float(loss.mean()), 0.)
        loss.mean().backward()
        self.assertGreater(float(new.grad.norm()), 0.)
        self.assertTrue(torch.all(kl == 0))

    def test_clipping_and_kl_reference(self):
        from minireact.rl.model import clipped_objective
        new = torch.tensor([0.], requires_grad=True)
        old, reference = torch.tensor([-2.]), torch.tensor([-1.])
        loss, kl, clipped = clipped_objective(new, old, reference, 1.)
        self.assertEqual(float(clipped), 1.)
        self.assertGreater(float(kl), 0.)
        self.assertTrue(torch.isfinite(loss).all())
