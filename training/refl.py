"""Reward fine-tuning (ReFL / DRaFT style): differentiable rewards through the sampler head and
the Mimi decoder.

The model is rolled out without gradients. The generated frames are then the teacher-forced
context of one backbone pass with gradients, the sampler head is re-applied on the rollout's own
noise (its output is the rollout itself, now differentiable), the frozen Mimi decoder turns it
into audio, and the rewards are backpropagated: UTMOS, and the CTC log-likelihood of the text
under a frozen CTC ASR.

For ctc_weight==0 only UTMOS is used and no text scorer is loaded.
For omniASR CTC models (hf-audio/omniasr-ctc-*) targets are the raw transcript_orig text.
"""

import random
import re
import unicodedata
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from pocket_tts.models.mimi import MimiModel, build_mimi
from pocket_tts.modules.stateful_module import init_states
from pocket_tts.utils.config import load_config
from pocket_tts.utils.utils import download_if_necessary
from pocket_tts.utils.weights_loading import get_mimi_state_dict
from training.args import ReflArgs
from training.eval.librispeech import MIN_FRAMES
from training.modules.model import TrainableTTS
from training.modules.utils import disable_grad, stamp_state_names

UNSCORABLE = re.compile(r"[\d@/_#%$&+=*<>\\|~^]")


class Rewards:
    """The frozen scorers, and the Mimi that decodes the rollouts for them."""

    def __init__(self, ra: ReflArgs, device: torch.device, mimi: MimiModel):
        try:
            import torchaudio
            from utmos_pytorch import UTMOSScoreTorch
        except ImportError as e:
            raise ImportError(
                f"refl needs utmos-pytorch and torchaudio ({e}); install utmos-pytorch"
            ) from e

        self.device = device
        self.mimi = mimi
        if ra.reward_decoder:
            config = load_config(Path(ra.reward_decoder))
            weights = config.mimi.weights_path or config.weights_path
            assert weights, f"{ra.reward_decoder} names no Mimi weights"
            self.mimi = build_mimi(config.mimi)
            self.mimi.load_state_dict(get_mimi_state_dict(download_if_necessary(weights)))
            self.mimi.to(device).eval()
            stamp_state_names(self.mimi)
            disable_grad(self.mimi)
        self.resample = partial(
            torchaudio.functional.resample, orig_freq=self.mimi.sample_rate, new_freq=16000
        )
        self.utmos = UTMOSScoreTorch(device=str(device)).model
        disable_grad(self.utmos)
        # cuDNN's RNN backward refuses eval mode; the single-layer LSTM has no dropout.
        for m in self.utmos.modules():
            if isinstance(m, torch.nn.LSTM):
                m.train()

        self.ctc = None
        self.processor = None
        self.vocab = None
        self.blank = None
        self.ctc_kind = None
        if ra.ctc_weight > 0:
            self._load_ctc(ra, device)

    def _load_ctc(self, ra: ReflArgs, device: torch.device):
        from transformers import AutoModelForCTC, AutoProcessor, Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC
        name = ra.ctc_model
        if "omniasr" in name.lower():
            self.processor = AutoProcessor.from_pretrained(name)
            self.ctc = AutoModelForCTC.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
            self.blank = self.ctc.config.pad_token_id
            self.ctc_kind = "omni"
        else:
            self.ctc = Wav2Vec2ForCTC.from_pretrained(name).to(device).eval()
            self.vocab = Wav2Vec2CTCTokenizer.from_pretrained(name).get_vocab()
            self.blank = self.ctc.config.pad_token_id
            self.ctc_kind = "wav2vec2"
        disable_grad(self.ctc)

    def utmos_score(self, wav16: torch.Tensor) -> torch.Tensor:
        x = wav16[None, None]
        one = torch.ones(1, dtype=torch.int, device=x.device)
        return self.utmos(x, domains=0 * one, judge_id=288 * one).mean() * 2 + 3

    def ctc_targets(self, text: str):
        """Targets for the configured CTC scorer. Returns None when unscorable."""
        if not text or not str(text).strip():
            return None
        if self.ctc_kind == "omni":
            ids = self.processor.tokenizer(str(text), add_special_tokens=False).get("input_ids", [])
            if not ids:
                return None
            return str(text)
        t = unicodedata.normalize("NFC", str(text)).replace("ʼ", "'").replace("’", "'").upper()
        t = " ".join("".join(ch if (ch.isalpha() or ch == "'") else " " for ch in t).split())
        if not t:
            return None
        ids = []
        for ch in t:
            key = "|" if ch == " " else ch
            if key not in self.vocab:
                return None
            ids.append(self.vocab[key])
        return ids or None

    def ctc_loss(self, wav16: torch.Tensor, tgt) -> torch.Tensor:
        """Per-character CTC negative log-likelihood of the target text (differentiable w.r.t. wav16)."""
        if self.ctc_kind == "omni":
            # Normalize as OmniASR feature extractor does (do_normalize=True), in torch.
            x = wav16.float().unsqueeze(0)  # [1, T]
            x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)
            # OmniASR processor uses [B, 1, T] (channels-first) input.
            x = x.unsqueeze(1)  # [1, 1, T]
            attn = torch.ones(1, x.shape[-1], device=x.device, dtype=torch.long)
            labels = self.processor.tokenizer(tgt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.ctc.device)
            if labels.numel() == 0:
                return torch.tensor(0.0, device=wav16.device)
            out = self.ctc(input_values=x.to(self.ctc.dtype), padding_mask=attn, labels=labels)
            return out.loss.float()
        x = (wav16 - wav16.mean()) / torch.sqrt(wav16.var() + 1e-7)
        logp = self.ctc(x[None]).logits.float().log_softmax(-1)[0]
        tgt_ids = tgt if isinstance(tgt, list) else []
        return F.ctc_loss(
            logp[:, None],
            torch.tensor(tgt_ids, device=logp.device)[None],
            torch.tensor([logp.shape[0]]),
            torch.tensor([len(tgt_ids)]),
            blank=self.blank,
            reduction="sum",
            zero_infinity=True,
        ) / max(1, len(tgt_ids))


def refl_loss(
    model: TrainableTTS,
    texts: list[str] | None,
    text_tokens: list[torch.Tensor],
    voice: torch.Tensor,  # [B, Tv, C] voice prompt latents
    num_voice_prompt_frames: torch.Tensor,  # [B]
    mask: torch.Tensor,  # [B, T] the real rows' valid frames
    rewards: Rewards,
    ra: ReflArgs,
) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
    """Roll out up to ra.rows scorable rows; return (weighted reward loss or None, stats)."""
    fl, mimi = model.flow_lm, rewards.mimi
    device = voice.device
    if texts is None:
        texts = ["" for _ in text_tokens]
    if ra.ctc_weight > 0:
        targets = [rewards.ctc_targets(t) for t in texts]
        scorable = [(b, t) for b, t in enumerate(targets) if t is not None][: ra.rows]
    else:
        scorable = [(b, None) for b in range(min(len(text_tokens), ra.rows))]
    rows = [b for b, _ in scorable]
    stats = {"refl_rows": torch.tensor(float(len(rows)))}
    if not rows:
        return None, stats
    R = len(rows)
    toks = [text_tokens[b] for b in rows]
    voice, nvf = voice[rows], num_voice_prompt_frames[rows]
    max_frames = int(ra.max_sec * mimi.frame_rate)
    noises: list[torch.Tensor] = []
    outs = model.generate(
        toks,
        [voice[b, : int(nvf[b])] for b in range(R)],
        max_frames=max_frames,
        temp=ra.temp,
        noises=noises,
    )
    lens = [o.shape[0] for o in outs]
    ok = [MIN_FRAMES <= n < max_frames for n in lens]
    gen = torch.tensor(lens, device=device, dtype=torch.float)
    stats["refl_ok"] = torch.tensor(sum(ok) / R)  # rows that emitted EOS in time
    stats["refl_len_ratio"] = (gen / mask[rows].sum(1)).mean()  # rollout / real utterance length
    if not any(ok):
        return None, stats

    T = max(lens)
    lat = torch.stack([F.pad(o, (0, 0, 0, T - o.shape[0])) for o in outs])
    norm = (lat - fl.emb_mean) / fl.emb_std
    noise = torch.stack(noises[:T], dim=1)
    lens_t = torch.tensor(lens, device=device)
    valid = torch.arange(T, device=device)[None, :] < lens_t[:, None]
    z = model.backbone_z(fl, norm, toks, voice, nvf, cfg_dropout=False)
    x = model.flow.decode(partial(fl.flow_net, z.float()), noise.float(), 1)
    stats["refl_parity"] = (x.detach() - norm)[valid].abs().max()  # ~0: x is the rollout
    # Frames past a row's end repeat its last frame; the decoder is causal, so they
    # cannot reach the row's own samples, which are cut at its length.
    last = norm[torch.arange(R, device=device), (lens_t - 1).clamp(min=0)]
    x = torch.where(valid[..., None], x, last[:, None])
    ratio = round(mimi.encoder_frame_rate / mimi.frame_rate)
    state = init_states(mimi, R, (T + MIN_FRAMES) * ratio)
    audio = mimi.decode_from_latent(x * fl.emb_std + fl.emb_mean, state)[:, 0]

    moses, ctcs = [], []
    for b in range(R):
        if not ok[b]:
            continue
        w16 = rewards.resample(
            audio[b, random.randint(0, ra.max_shift) : lens[b] * mimi.frame_size]
        )
        if ra.utmos_weight > 0:
            moses.append(rewards.utmos_score(w16))
        if ra.ctc_weight > 0 and scorable[b][1] is not None:
            ctcs.append(rewards.ctc_loss(w16, scorable[b][1]))
    stats["refl_utmos"] = torch.stack(moses).mean().detach() if moses else torch.tensor(float("nan"))
    stats["refl_ctc"] = torch.stack(ctcs).mean().detach() if ctcs else torch.tensor(float("nan"))
    loss = torch.tensor(0.0, device=device)
    if moses and ra.utmos_weight > 0:
        loss = loss - ra.utmos_weight * torch.stack(moses).mean()
    if ctcs and ra.ctc_weight > 0:
        loss = loss + ra.ctc_weight * torch.stack(ctcs).mean()
    return (loss if (moses or ctcs) else None), stats
