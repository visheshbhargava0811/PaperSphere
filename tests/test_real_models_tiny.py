"""Exercise the real model wrappers (BART summarizer + streaming, BART zero-shot
intent, Sentence-Transformers BERT encoder, HF chat LLM) against tiny randomly
initialised models built locally, so the generate/stream/pipeline plumbing is
tested without downloading the real checkpoints. Outputs are gibberish; we only
check shapes, types and that nothing crashes."""

import json

import numpy as np
import pytest

transformers = pytest.importorskip("transformers")
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers  # noqa: E402

CORPUS = ["quantum error correction surface codes", "graph neural networks for molecules",
          "the user is looking for research papers on a topic",
          "transformers use self attention", "black holes evaporate"] * 20


def _tokenizer(tmp, cls, **special):
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    specials = ["<pad>", "<s>", "</s>", "<unk>", "<mask>", "[CLS]", "[SEP]", "<|im_start|>", "<|im_end|>"]
    tok.train_from_iterator(CORPUS, trainers.WordLevelTrainer(special_tokens=specials))
    if special.get("bos_token") == "<s>":  # BART wraps text as <s> A </s> (</s></s> B </s>)
        ids = {t: tok.token_to_id(t) for t in ("<s>", "</s>")}
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>", special_tokens=list(ids.items()))
    # like the real BART/Qwen tokenizers: no token_type_ids
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok,
                                                model_input_names=["input_ids", "attention_mask"],
                                                **special)
    fast.save_pretrained(tmp)
    return fast


@pytest.fixture(scope="module")
def tiny_bart(tmp_path_factory):
    d = tmp_path_factory.mktemp("bart")
    tok = _tokenizer(d, None, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    cfg = transformers.BartConfig(vocab_size=len(tok), d_model=32, encoder_layers=1, decoder_layers=1,
                                  encoder_attention_heads=2, decoder_attention_heads=2,
                                  encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=1100,
                                  pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
                                  eos_token_id=tok.eos_token_id, decoder_start_token_id=tok.eos_token_id,
                                  forced_bos_token_id=None)
    transformers.BartForConditionalGeneration(cfg).save_pretrained(d)
    return str(d), tok, cfg


def test_bart_summarizer_batch_and_stream(tiny_bart):
    from papersphere.summarizer import BartSummarizer, map_reduce_summarize

    path, _, _ = tiny_bart
    s = BartSummarizer(path, device="cpu")
    out = s.summarize(["quantum error correction surface codes"] * 5, max_length=8, min_length=2, batch_size=2)
    assert len(out) == 5 and all(isinstance(o, str) for o in out)
    streamed = list(s.stream("graph neural networks for molecules", max_length=8, min_length=2))
    assert all(isinstance(t, str) for t in streamed)
    assert s.token_len("black holes evaporate") == 3
    long_text = ". ".join(["Quantum error correction surface codes"] * 400) + "."
    final, partials = map_reduce_summarize(long_text, s, chunk_tokens=200, chunk_summary_len=10, final_len=12)
    assert isinstance(final, str) and len(partials) > 1


def test_bart_zero_shot_intent(tiny_bart, tmp_path):
    from papersphere.intent import LABELS, ZeroShotIntent

    path, tok, cfg = tiny_bart
    cfg = transformers.BartConfig(**{**cfg.to_dict(), "num_labels": 3,
                                     "id2label": {0: "contradiction", 1: "neutral", 2: "entailment"},
                                     "label2id": {"contradiction": 0, "neutral": 1, "entailment": 2}})
    transformers.BartForSequenceClassification(cfg).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    intent, score = ZeroShotIntent(str(tmp_path), device="cpu").classify("find papers on black holes")
    assert intent in LABELS and 0 <= score <= 1


def test_sentence_transformer_bert_encoder(tmp_path):
    from sentence_transformers import SentenceTransformer, models as st_models

    from papersphere.search import embed

    tok = _tokenizer(tmp_path, None, pad_token="<pad>", unk_token="<unk>", cls_token="[CLS]",
                     sep_token="[SEP]", mask_token="<mask>")
    bert_cfg = transformers.BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1,
                                       num_attention_heads=2, intermediate_size=64)
    transformers.BertModel(bert_cfg).save_pretrained(tmp_path)
    word = st_models.Transformer(str(tmp_path), max_seq_length=64)
    enc = SentenceTransformer(modules=[word, st_models.Pooling(32, "mean")], device="cpu")
    v = embed(enc, ["quantum error correction", "graph neural networks", "black holes"])
    assert v.shape == (3, 32) and v.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_hf_chat_llm(tmp_path):
    from papersphere.insights import HFChatLLM, extract_insights

    tok = _tokenizer(tmp_path, None, pad_token="<pad>", eos_token="<|im_end|>", unk_token="<unk>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }} {{ m['content'] }}<|im_end|>"
                         "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant{% endif %}")
    tok.save_pretrained(tmp_path)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=1, intermediate_size=64,
                                   max_position_embeddings=4096, eos_token_id=tok.eos_token_id,
                                   pad_token_id=tok.pad_token_id)
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(tmp_path)
    llm = HFChatLLM(str(tmp_path), device="cpu")
    reply = llm.chat("system", "quantum error correction", max_new_tokens=5)
    assert isinstance(reply, str)
    out = extract_insights(llm, "T", ["quantum error correction surface codes"])
    assert set(out) == {"Problem", "Approach", "Key results", "Limitations"}


def test_openai_compatible_llm(monkeypatch):
    import requests

    from papersphere.insights import OpenAIChatLLM

    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": " ### Problem\n- x "}}]}

    def fake_post(url, headers, timeout, json):
        seen.update(url=url, body=json)
        return Resp()

    monkeypatch.setattr(requests, "post", fake_post)
    llm = OpenAIChatLLM(model="qwen2.5-7b-instruct", base_url="http://localhost:1234/v1/")
    assert llm.chat("s", "u") == "### Problem\n- x"
    assert seen["url"] == "http://localhost:1234/v1/chat/completions"
    assert seen["body"]["messages"][1] == {"role": "user", "content": "u"}
