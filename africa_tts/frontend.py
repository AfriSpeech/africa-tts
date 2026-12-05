"""Text -> the IPA that Africa TTS was trained on.

African languages go through africa-g2p's rule tables; English and French through
espeak-ng. Automatic code-switching is language-agnostic: whichever of the two
supported loan languages (English, French) a word/phrase belongs to is detected
by longest-match phrase lookup and phonemized with its own phonology — not the
host language's. Phrases present in both lexicons resolve in favour of the
language tied to the host's region (French for francophone countries, English
otherwise).

Also runs before phonemization, optionally:
- punctuation/capitalization restoration (AfriPunctCap, int8 CPU),
- number-to-words expansion (cardinals, ordinals, decimals, units) in the
  numeral language of the host's country (English or French).
"""

import gzip
import re
from functools import lru_cache
from pathlib import Path

from africa_g2p import g2p
from africa_g2p.codeswitch import load_merged_lexicons

from .numbers import normalize_numbers, spell_abbreviations

_DATA_DIR = Path(__file__).resolve().parent / "data"
_PUNCT = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)

# Greek/Cyrillic lookalikes that keyboards and websites (and FLORES) use for African Latin
# letters, e.g. Twi "ԑ" (Cyrillic) or Ewe "ͻ" (Greek) for ɛ and ɔ. The G2P tables only know the
# Latin letters. Kept in sync with LOOKALIKES in mobile/frontend/africa_tts_frontend.c.
LOOKALIKES = {
    "ͻ": "ɔ", "Ͻ": "Ɔ", "ԑ": "ɛ", "Ԑ": "Ɛ", "ε": "ɛ", "Ε": "Ɛ", "Γ": "Ɣ", "γ": "ɣ",
    "ῖ": "ĩ",
}
_LOOKALIKES = str.maketrans(LOOKALIKES)

# Host languages spoken in francophone African countries: their embedded French
# wins over English when a phrase exists in both lexicons, and numbers expand in
# French. Derived from the training manifest countries (BJ, BF, BI, CM, CF, TD,
# KM, CG, CD, CI, DJ, GA, GN, MG, ML, NE, RW, SN, SC, TG).
FRANCOPHONE_LANGS = frozenset({
    "ajg", "bas", "bci", "bum", "daf", "dua", "dyu", "ewo", "fon", "guw", "gxx",
    "kbp", "kin", "lin", "lub", "mlg", "mos", "ngb", "nnb", "run", "sag", "shr",
    "sop", "tll", "tui", "wol",
})
# aliases for the loan languages themselves
_FR_ALIASES = {"fr", "fra", "fre", "f"}
_EN_ALIASES = {"en", "eng", "en-us", "en_us"}


@lru_cache(maxsize=1)
def _fr_backend():
    from phonemizer.backend import EspeakBackend
    return EspeakBackend("fr-fr", preserve_punctuation=True, with_stress=False)


@lru_cache(maxsize=100_000)
def _fr_word_ipa(word: str) -> str:
    out = _fr_backend().phonemize([word], strip=True)[0]
    out = re.sub(r"\((?:en|fr)\)", "", out)
    return re.sub(r"\s+", " ", out).strip()


def numeral_lang(lang: str) -> str:
    """Which language numbers expand into for host `lang`."""
    from africa_g2p.codeswitch import FRANCOPHONE_LANGS
    return "fr" if (lang in FRANCOPHONE_LANGS or lang in ("fr", "fra", "fre", "f")) else "en"


def to_ipa(text: str, lang: str, codeswitch: bool = True,
           numbers: bool = True, restore_punct: bool = False) -> str:
    """Convert `text` in language `lang` (ISO 639-3 code, e.g. "twi", "eng") to model IPA.

    `codeswitch`: embedded English and French words/phrases are detected by
    longest-match phrase lookup and phonemized with their own phonology
    (espeak), while the rest uses the host language's G2P. Collisions between the
    two loan languages resolve by host region (see FRANCOPHONE_LANGS).
    `numbers`: "5 km", "2nd", "3.5" are expanded to words first, in the numeral
    language of the host's country (English or French).
    `restore_punct`: run the int8 CPU punctuation/capitalization model first.
    """
    clean_text = text.translate(_LOOKALIKES)
    if restore_punct:
        from .punctuation import restore_punctuation
        clean_text = restore_punctuation(clean_text)
    if numbers:
        clean_text, protected = normalize_numbers(clean_text, numeral_lang(lang), markers=True)
    else:
        protected = set()
    # initialisms (USA, FAQ, U.S.A, U.K, ...) -> English letter names; also carries
    # the AM/PM tokens the number pass uppercased
    clean_text, prot2, ipa_overrides = spell_abbreviations(clean_text, markers=True)
    protected = frozenset(protected | prot2)
    if lang in _FR_ALIASES:
        # French host: per-word espeak-fr (same treatment the training data got)
        words = []
        for w in clean_text.split():
            lead, core, trail = _PUNCT.match(w).groups()
            if core.lower() in ipa_overrides:
                ipa = ipa_overrides[core.lower()]
            else:
                ipa = _fr_word_ipa(core) if core else ""
            words.append(lead + ipa + trail)
        return " ".join(words)
    if lang not in _EN_ALIASES:
        if codeswitch:
            from africa_g2p.codeswitch import convert_codeswitch as _cs
            return _cs(clean_text, lang, load_merged_lexicons(lang),
                       lambda w, l: g2p(w, l, output="ipa"),
                       protected=frozenset(protected),
                       ipa_overrides=ipa_overrides)
        return g2p(clean_text, lang, output="ipa")
    words = []
    for w in clean_text.split():
        lead, core, trail = _PUNCT.match(w).groups()
        if core.lower() in ipa_overrides:
            ipa = ipa_overrides[core.lower()]
        else:
            ipa = g2p(core, lang, output="ipa").replace(" ", "") if core else ""
        words.append(lead + ipa + trail)
    return " ".join(words)