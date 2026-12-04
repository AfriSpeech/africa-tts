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

from .numbers import normalize_numbers, spell_abbreviations

_DATA_DIR = Path(__file__).resolve().parent / "data"
_LEXICON_EN = _DATA_DIR / "codeswitch_en.tsv.gz"
_LEXICON_EN_EXTRA = _DATA_DIR / "codeswitch_en_extra.tsv.gz"
_LEXICON_FR = _DATA_DIR / "codeswitch_fr.tsv.gz"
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


def _load_tsv_gz(path: Path) -> dict[str, str]:
    lexicon = {}
    if not path.exists():
        return lexicon
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0]:
                lexicon[p[0].lower()] = p[1]
    return lexicon


@lru_cache(maxsize=2)
def _load_codeswitch_lexicon() -> dict[str, str]:
    """The bundled English code-switching lexicon (phrase -> espeak en-us IPA)."""
    lexicon = _load_tsv_gz(_LEXICON_EN)
    if not lexicon:
        try:
            from africa_g2p.codeswitch import load_codeswitch_dict
            return load_codeswitch_dict()
        except ImportError:
            return {}
    lexicon.update(_load_tsv_gz(_LEXICON_EN_EXTRA))  # number-word supplement
    return lexicon


@lru_cache(maxsize=1)
def _load_french_lexicon() -> dict[str, str]:
    """The bundled French code-switching lexicon (phrase -> espeak fr-fr IPA)."""
    return _load_tsv_gz(_LEXICON_FR)


def _merge_lexicons(lang: str) -> dict[str, str]:
    """English + French lexicons merged for host `lang`, resolving collisions
    in favour of the host region's loan language."""
    en = _load_codeswitch_lexicon()
    fr = _load_french_lexicon()
    if not en and not fr:
        return {}
    merged = dict(en)
    if lang in FRANCOPHONE_LANGS or lang in _FR_ALIASES:
        # French context: French spellings win
        merged.update(fr)
        for k, v in en.items():
            merged.setdefault(k, v)
    else:
        for k, v in fr.items():
            merged.setdefault(k, v)
    return merged


def _convert_codeswitch(text: str, lang: str, lexicon: dict[str, str],
                        bypass: frozenset[int] = frozenset(),
                        ipa_overrides: dict[str, str] | None = None) -> str:
    """Greedy longest-match code-switching: prioritises longer phrases (up to 5 words)
    before shorter individual words. Matched phrases come out in their own
    language's IPA; everything else goes through the host language's G2P.

    `bypass`: token indices that skip the lexicon and the host G2P — they are
    phonemized from `ipa_overrides` (exact IPA from the expansion passes: AM/PM
    letter names, spelled initialisms), falling back to English letter g2p.
    """
    overrides = ipa_overrides or {}
    words = text.split()
    out = []
    i = 0
    n = len(words)
    while i < n:
        if i in bypass:
            lead, core, trail = _PUNCT.match(words[i]).groups()
            ipa = overrides.get(core.lower()) or (
                g2p(core, "eng", output="ipa").replace(" ", "") if core else "")
            out.append(lead + (ipa or core) + trail)
            i += 1
            continue
        matched = False
        for k in (5, 4, 3, 2, 1):
            if i + k <= n and not (set(range(i, i + k)) & bypass):
                window = words[i:i + k]
                lead, first_core, _ = _PUNCT.match(window[0]).groups()
                _, last_core, trail = _PUNCT.match(window[-1]).groups()
                if k == 1:
                    phrase = first_core.lower()
                else:
                    middle = [_PUNCT.match(w).groups()[1].lower() for w in window[1:-1]]
                    phrase = " ".join([first_core.lower()] + middle + [last_core.lower()])

                if phrase in lexicon:
                    out.append(lead + lexicon[phrase] + trail)
                    i += k
                    matched = True
                    break
        if not matched:
            lead, core, trail = _PUNCT.match(words[i]).groups()
            if core:
                ipa = g2p(core, lang, output="ipa")
                out.append(lead + ipa + trail)
            else:
                out.append(words[i])
            i += 1
    return " ".join(out)


def numeral_lang(lang: str) -> str:
    """Which language numbers expand into for host `lang`."""
    return "fr" if (lang in FRANCOPHONE_LANGS or lang in _FR_ALIASES) else "en"


@lru_cache(maxsize=1)
def _fr_backend():
    from phonemizer.backend import EspeakBackend
    return EspeakBackend("fr-fr", preserve_punctuation=True, with_stress=False)


@lru_cache(maxsize=100_000)
def _fr_word_ipa(word: str) -> str:
    out = _fr_backend().phonemize([word], strip=True)[0]
    out = re.sub(r"\((?:en|fr)\)", "", out)
    return re.sub(r"\s+", " ", out).strip()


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
            lexicon = _merge_lexicons(lang)
            if lexicon:
                return _convert_codeswitch(clean_text, lang, lexicon,
                                           bypass=frozenset(protected),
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