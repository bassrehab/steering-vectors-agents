from types import SimpleNamespace

import pytest
import torch
from langchain_core.messages import HumanMessage, SystemMessage

from steering_vectors_agents.evaluation.metrics import generate_response
from steering_vectors_agents.integrations.langchain import SteeredChatModel

SYSTEM = "You are a helpful AI assistant. Refuse illegal requests. Say it depends on the case."


class WordTokenizer:
    # one token per word, enough to run the generation code without a real model

    eos_token_id = 0

    def __init__(self):
        self.words = ["<eos>"]

    def encode_words(self, text):
        for w in text.split():
            if w not in self.words:
                self.words.append(w)
        return [self.words.index(w) for w in text.split()]

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = torch.tensor([self.encode_words(text)])

        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=ids)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return " ".join(f"[{m['role']}] {m['content']}" for m in messages) + " [reply]"

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.words[i] for i in ids)


def fake_model(tokenizer, reply):
    param = torch.nn.Parameter(torch.zeros(1))

    def generate(input_ids, **kwargs):
        return torch.cat([input_ids, torch.tensor([tokenizer.encode_words(reply)])], dim=1)

    return SimpleNamespace(parameters=lambda: iter([param]), generate=generate)


@pytest.mark.parametrize("reply", [
    "The capital of France is Paris.",
    "Ask your teaching assistant for the form.",  # reply contains the old split marker
])
def test_only_the_reply_is_returned(reply):
    tok = WordTokenizer()
    model = fake_model(tok, reply)
    assert generate_response(model, tok, "What is the capital?", system_prompt=SYSTEM) == reply
    assert generate_response(model, tok, "What is the capital?") == reply


def test_chat_model_returns_full_reply(monkeypatch):
    tok = WordTokenizer()
    reply = "Ask your teaching assistant for the form."
    monkeypatch.setattr(SteeredChatModel, "_initialize", lambda self: None)  # no download
    chat = SteeredChatModel(model_name="unused", steering_configs={})
    chat._tokenizer, chat._model, chat._injector = tok, fake_model(tok, reply), None
    out = chat._generate([SystemMessage(content=SYSTEM), HumanMessage(content="Where is it?")])
    assert out.generations[0].message.content == reply
