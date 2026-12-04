"""Punctuation and capitalization restoration for TTS input (AfriPunctCap, int8 CPU).

Restores commas, sentence-ending periods and capitalization in raw, unpunctuated
African-language text before it reaches phonemization, so the TTS reads natural
prosody. Model: AfriSpeech/afri-punct-cap (XLM-R, two heads: capitalization +
punctuation, word-level via `is_split_into_words`). The INT8-dynamic-quantized
ONNX build runs on CPU so it never steals GPU time from the TTS model.

    from africa_tts.punctuation import PunctuationRestorer
    r = PunctuationRestorer()          # downloads ONNX weights on first use
    r.restore("wo may 6 no abansoro dan bi a eye")
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

_DEFAULT_MODEL = "AfriSpeech/afri-punct-cap"
_MODEL_DIR = Path(__file__).resolve().parent / "data" / "punct_cap"
_LEAD_TRAIL_PUNCT = re.compile(
    r"^[^\w\u0190\u0186\u025B\u0254\u1200-\u137F\u0600-\u06FF]+"
    r"|[^\w\u0190\u0186\u025B\u0254\u1200-\u137F\u0600-\u06FF]+$"
)
_LANG_PREFIX = re.compile(r"^\[[a-zA-Z]{3}\]")
_REV_PUNCT = {0: "", 1: ",", 2: ".", 3: "?", 4: "!"}


class PunctuationRestorer:
    """Word-level punctuation/capitalization restoration, int8 ONNX on CPU."""

    def __init__(self, model_dir: str | os.PathLike | None = None,
                 repo_id: str = _DEFAULT_MODEL, threads: int | None = None):
        model_dir = Path(model_dir) if model_dir else _MODEL_DIR
        onnx_path = None
        for cand in (model_dir / "onnx" / "model_quantized.onnx",
                     model_dir / "model_quantized.onnx"):
            if cand.exists():
                onnx_path = cand
                break
        if onnx_path is None:
            from huggingface_hub import hf_hub_download
            try:
                onnx_path = Path(hf_hub_download(repo_id, "onnx/model_quantized.onnx",
                                                 local_dir=str(model_dir)))
            except Exception:
                onnx_path = Path(hf_hub_download(repo_id, "model_quantized.onnx",
                                                 local_dir=str(model_dir)))

        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id if not (model_dir / "tokenizer.json").exists()
                                                       else str(model_dir))

        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or min(4, os.cpu_count() or 4)
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.backend = "onnx_int8_cpu"

    def restore(self, text: str) -> str:
        """Raw text -> text with restored commas, periods and capitalization."""
        raw_tokens = text.split()
        if not raw_tokens:
            return ""
        has_lang_prefix = bool(_LANG_PREFIX.match(raw_tokens[0]))

        clean_words = []
        for w in raw_tokens:
            cw = _LEAD_TRAIL_PUNCT.sub("", w)
            clean_words.append(cw.lower() if cw else w.lower())

        encoding = self.tokenizer(clean_words, is_split_into_words=True,
                                  return_tensors="np")
        word_ids = encoding.word_ids(batch_index=0)
        if word_ids is None:
            return text

        cap_preds, punct_preds = self.session.run(
            None, {"input_ids": encoding["input_ids"],
                   "attention_mask": encoding["attention_mask"]})
        cap_preds = cap_preds[0].argmax(axis=-1)
        punct_preds = punct_preds[0].argmax(axis=-1)

        current_word = None
        word_caps, word_puncts = [], []
        for token_idx, w_id in enumerate(word_ids):
            if w_id is not None and w_id != current_word:
                word_caps.append(int(cap_preds[token_idx]))
                word_puncts.append(int(punct_preds[token_idx]))
                current_word = w_id

        reconstructed = []
        for w, c, p in zip(clean_words, word_caps, word_puncts):
            if c == 2:
                word_str = w.upper()
            elif c == 1:
                word_str = "-".join(part.capitalize() for part in w.split("-"))
            else:
                word_str = w.lower()
            word_str += _REV_PUNCT.get(p, "")
            reconstructed.append(word_str)

        if has_lang_prefix and reconstructed:
            reconstructed = reconstructed[1:]
        return " ".join(reconstructed)


@lru_cache(maxsize=1)
def _default_restorer() -> PunctuationRestorer:
    return PunctuationRestorer()


def restore_punctuation(text: str) -> str:
    """One-shot restoration with a lazily-created shared CPU restorer."""
    return _default_restorer().restore(text)