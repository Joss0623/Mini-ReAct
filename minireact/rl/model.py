"""Optional torch/transformers policy, loaded only for local training/inference."""
from contextlib import nullcontext
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from minireact.client import ClientError
from .protocol import chat_messages, parse_action


def load_model(path, device="auto", *, training=False):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if not training and device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.eos_token_id is None:
        raise ValueError("Training requires a tokenizer with an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device)
    model.config.use_cache = False
    # Identical deterministic network in sampling/log-prob forwards; randomness
    # comes from the categorical policy, not dropout masks.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0
    return model, tokenizer


def autocast(model):
    if next(model.parameters()).device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def action_logps(model, decision, temperature=1.0):
    """Only generated actions carry loss; all previous observations are context."""
    prompt, output = decision["prompt_ids"], decision["output_ids"]
    if not prompt or not output:
        raise ValueError("Need a nonempty prompt and sampled action")
    device = next(model.parameters()).device
    ids = torch.tensor([prompt+output], device=device)
    # Last O+1 logits predict the O sampled tokens, plus one unused next token.
    with autocast(model):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       use_cache=False, logits_to_keep=len(output)+1).logits[0, :-1].float()/temperature
    labels = torch.tensor(output, device=device)
    return logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)


def clipped_objective(new, old, reference, advantage, *, clip=.2, beta=.02):
    ratio = (new-old).exp()
    surrogate = torch.minimum(ratio*advantage, ratio.clamp(1-clip, 1+clip)*advantage)
    # Nonnegative k3 estimator of KL(policy || reference), same sampled tokens.
    delta = reference-new
    kl = delta.exp()-delta-1
    return -surrogate+beta*kl, kl, (abs(ratio-1) > clip).float()


class LocalPolicy:
    mode = "local_policy"

    def __init__(self, model, tokenizer, *, temperature=1.0, max_new_tokens=160, max_context=4096):
        self.model, self.tokenizer = model, tokenizer
        self.temperature, self.max_new_tokens, self.max_context = temperature, max_new_tokens, max_context
        self.reset()

    def reset(self):
        self.decisions = []

    def complete(self, messages, tools, *, timeout):
        prompt = self.tokenizer.apply_chat_template(chat_messages(messages, tools),
                    tokenize=True, add_generation_prompt=True)
        if len(prompt)+self.max_new_tokens > self.max_context:
            raise ClientError("Context budget exceeded; observations were not silently truncated")
        device = next(self.model.parameters()).device
        ids = torch.tensor([prompt], device=device)
        self.model.eval()
        kwargs = {"do_sample": self.temperature > 0, "max_new_tokens": self.max_new_tokens,
                  "use_cache": True, "pad_token_id": self.tokenizer.pad_token_id,
                  "eos_token_id": self.tokenizer.eos_token_id, "max_time": max(.1, timeout)}
        if self.temperature > 0:
            # No top-k/top-p warping: old/current log-probs use this same policy.
            kwargs.update(temperature=self.temperature, top_k=0, top_p=1.0)
        with torch.no_grad(), autocast(self.model):
            generated = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
            output = generated[0, len(prompt):].tolist()
            decision = {"prompt_ids": prompt, "output_ids": output,
                        "truncated": not output or output[-1] != self.tokenizer.eos_token_id}
            decision["old_logps"] = action_logps(self.model, decision, self.temperature or 1).cpu().tolist()
        self.decisions.append(decision)
        text = self.tokenizer.decode(output, skip_special_tokens=True).strip()
        return parse_action(text, f"policy_{len(self.decisions)}")
