"""Number-to-words for TTS frontends: cardinals, ordinals, decimals and units.

Pure Python (no num2words dependency). English and French only, since those are
the numeral languages African multilingual TTS expands into (English in
anglophone countries, French in francophone ones); the host language picks which.
"""

import re

# --------------------------------------------------------------------------- English

_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
            "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
            "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
            "eighty", "ninety"]
_EN_SCALES = ["", " thousand", " million", " billion", " trillion"]
_EN_ORDINAL_ONES = ["zeroth", "first", "second", "third", "fourth", "fifth",
                    "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
                    "twelfth", "thirteenth", "fourteenth", "fifteenth",
                    "sixteenth", "seventeenth", "eighteenth", "nineteenth"]
_EN_ORDINAL_TENS = ["", "", "twentieth", "thirtieth", "fortieth", "fiftieth",
                    "sixtieth", "seventieth", "eightieth", "ninetieth"]


def _en_cardinal_under_100(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    tens, ones = divmod(n, 10)
    if ones == 0:
        return _EN_TENS[tens]
    return f"{_EN_TENS[tens]}-{_EN_ONES[ones]}"


def _en_cardinal_under_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(f"{_EN_ONES[hundreds]} hundred")
    if rest:
        parts.append(_en_cardinal_under_100(rest))
    return " ".join(parts)


def en_cardinal(n: int) -> str:
    if n < 0:
        return "minus " + en_cardinal(-n)
    if n == 0:
        return "zero"
    if n < 1000:
        return _en_cardinal_under_1000(n)
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    parts = []
    for gi in range(len(groups) - 1, -1, -1):
        g = groups[gi]
        if g == 0:
            continue
        parts.append(f"{_en_cardinal_under_1000(g)}{_EN_SCALES[gi]}")
    return " ".join(parts)


def en_ordinal(n: int) -> str:
    if n < 0:
        return "minus " + en_ordinal(-n)
    if n < 100:
        if n < 20:
            return _EN_ORDINAL_ONES[n]
        tens, ones = divmod(n, 10)
        if ones == 0:
            return _EN_ORDINAL_TENS[tens]
        return f"{_EN_TENS[tens]}-{_EN_ORDINAL_ONES[ones]}"
    rest = n % 100
    head = en_cardinal(n - rest)
    if rest == 0:
        # 100th, 1,000th, 10,000th: append -th to the scale word
        return f"{head}th"
    return f"{head} {en_ordinal(rest)}"


# --------------------------------------------------------------------------- French

_FR_ONES = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept",
            "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze",
            "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf"]
_FR_TENS = ["", "", "vingt", "trente", "quarante", "cinquante", "soixante",
            "", "quatre-vingt", "quatre-vingt-dix"]


def _fr_cardinal_under_100(n: int) -> str:
    if n < 20:
        return _FR_ONES[n]
    if 70 <= n < 80:
        return "soixante et onze" if n == 71 else f"soixante-{_fr_cardinal_under_100(n - 60)}"
    if 80 <= n < 90:
        return "quatre-vingts" if n == 80 else f"quatre-vingt-{_fr_cardinal_under_100(n - 80)}"
    if n == 90:
        return "quatre-vingt-dix"
    if 90 < n < 100:
        return f"quatre-vingt-{_fr_cardinal_under_100(n - 80)}"
    tens, ones = divmod(n, 10)
    if ones == 0:
        return _FR_TENS[tens]
    if ones == 1:
        return f"{_FR_TENS[tens]} et un"
    return f"{_FR_TENS[tens]}-{_FR_ONES[ones]}"


def _fr_cardinal_under_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds == 1:
        parts.append("cent")
    elif hundreds:
        plural = "s" if rest == 0 else ""
        parts.append(f"{_FR_ONES[hundreds]} cent{plural}")
    if rest:
        parts.append(_fr_cardinal_under_100(rest))
    return " ".join(parts) if parts else "zéro"


def fr_cardinal(n: int) -> str:
    if n < 0:
        return "moins " + fr_cardinal(-n)
    if n < 1000:
        return _fr_cardinal_under_1000(n)
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    parts = []
    for gi in range(len(groups) - 1, -1, -1):
        g = groups[gi]
        if g == 0:
            continue
        if gi == 0:
            parts.append(_fr_cardinal_under_1000(g))
        elif gi == 1:
            parts.append("mille" if g == 1 else f"{_fr_cardinal_under_1000(g)} mille")
        else:
            scale = "million" if gi == 2 else "milliard"
            plural = "s" if g > 1 else ""
            parts.append(f"{_fr_cardinal_under_1000(g)} {scale}{plural}")
    return " ".join(parts)


def fr_ordinal(n: int) -> str:
    if n < 0:
        return "moins " + fr_ordinal(-n)
    if n == 1:
        return "premier"
    card = fr_cardinal(n)
    if card.endswith("cinq"):
        return card[:-4] + "cinquième"
    if card.endswith("neuf"):
        return card[:-4] + "neuvième"
    if card[-1] in "es":
        return card[:-1] + "ième"
    return card + "ième"


# --------------------------------------------------------------------------- units
# unit as written in text -> (en singular, en plural, fr singular, fr plural)

UNITS = {
    "km": ("kilometer", "kilometers", "kilomètre", "kilomètres"),
    "cm": ("centimeter", "centimeters", "centimètre", "centimètres"),
    "mm": ("millimeter", "millimeters", "millimètre", "millimètres"),
    "m": ("meter", "meters", "mètre", "mètres"),
    "kg": ("kilogram", "kilograms", "kilogramme", "kilogrammes"),
    "g": ("gram", "grams", "gramme", "grammes"),
    "mg": ("milligram", "milligrams", "milligramme", "milligrammes"),
    "t": ("ton", "tons", "tonne", "tonnes"),
    "l": ("liter", "liters", "litre", "litres"),
    "ml": ("milliliter", "milliliters", "millilitre", "millilitres"),
    "cl": ("centiliter", "centiliters", "centilitre", "centilitres"),
    "kWh": ("kilowatt hour", "kilowatt hours", "kilowatt heure", "kilowatts heure"),
    "°C": ("degree Celsius", "degrees Celsius", "degré Celsius", "degrés Celsius"),
    "°F": ("degree Fahrenheit", "degrees Fahrenheit", "degré Fahrenheit", "degrés Fahrenheit"),
    "%": ("percent", "percent", "pour cent", "pour cent"),
    "$": ("dollar", "dollars", "dollar", "dollars"),
    "€": ("euro", "euros", "euro", "euros"),
    "£": ("pound", "pounds", "livre", "livres"),
    "h": ("hour", "hours", "heure", "heures"),
    "min": ("minute", "minutes", "minute", "minutes"),
    "s": ("second", "seconds", "seconde", "secondes"),
    "sec": ("second", "seconds", "seconde", "secondes"),
    "mo": ("month", "months", "mois", "mois"),
    "yr": ("year", "years", "an", "ans"),
    # time abbreviations are always read as English letter names ("two A M"),
    # whatever the host language; the frontend routes them through the shared
    # ALPHABET_IPA spelling (a+m -> ejɛm, p+m -> piɛm), bypassing the
    # code-switch lexicon so a dictionary entry can't capture them.
    "am": ("AM", "AM", "AM", "AM"),
    "pm": ("PM", "PM", "PM", "PM"),
}
# time abbreviations need a digit ("6am") and are spelled via ALPHABET_IPA;
# they are excluded from bare-unit expansion ("I am" must never become letters)
_TIME_ABBREVS = {"am", "pm"}

# English letter names, for spelling out initialisms (USA, FAQ, CEO, BBC, ...).
# Chosen for the africa-tts IPA inventory: j, ɛ, tʃ, dʒ, ʌ are all in vocab.
ALPHABET_IPA = {
    "a": "ej", "b": "bi", "c": "si", "d": "di", "e": "i", "f": "ɛf",
    "g": "dʒi", "h": "etʃ", "i": "aj", "j": "dʒej", "k": "kej", "l": "ɛl",
    "m": "ɛm", "n": "ɛn", "o": "ow", "p": "pi", "q": "kju", "r": "ar",
    "s": "ɛs", "t": "ti", "u": "ju", "v": "vi", "w": "dʌbəlju", "x": "ɛks",
    "y": "waj", "z": "zi",
}

_ABBREV = re.compile(r"^[A-Z]{2,}$")            # USA, FAQ, CEO, BBC
_ABBREV_DOTS = re.compile(r"^([A-Z]\.)+[A-Z]?\.?$")  # U.S.A., U.K.

def spell_abbreviations(text: str, markers: bool = False):
    """Spell all-caps initialisms (USA, FAQ, CEO, U.S.A., ...) letter-by-letter
    with English letter names.

    With `markers=True` returns `(text, protected, ipa)` where `protected` is the
    set of token indices to bypass the code-switch lexicon and `ipa` maps those
    tokens' lowercase surface to their exact joined IPA (one continuous chunk per
    abbreviation)."""
    tokens = text.split()
    out = []
    protected = set()
    ipa_map = {}
    out_pos = 0
    for tok in tokens:
        core = tok.strip(_STRIP)
        lead = tok[: len(tok) - len(tok.lstrip(_STRIP))]
        trail = tok[len(lead) + len(core):]
        bare = core.replace(".", "")
        is_abbrev = (_ABBREV.match(bare) or _ABBREV_DOTS.match(core)) and len(bare) >= 2
        if is_abbrev:
            ipa = "".join(ALPHABET_IPA[ch] for ch in bare.lower())
            entry = lead + core.lower() + trail
            ipa_map[core.lower()] = ipa
            protected.add(out_pos)
            out.append(entry)
            out_pos += 1
        else:
            out.append(tok)
            out_pos += len(tok.split())
    text_out = " ".join(out)
    if markers:
        return text_out, protected, ipa_map
    return text_out
# compound rate units: their own natural plural forms
RATE_UNITS = {
    "km/h": ("kilometer per hour", "kilometers per hour", "kilomètre par heure", "kilomètres par heure"),
    "km/s": ("kilometer per second", "kilometers per second", "kilomètre par seconde", "kilomètres par seconde"),
    "m/s": ("meter per second", "meters per second", "mètre par seconde", "mètres par seconde"),
    "km/h2": ("kilometer per hour squared", "kilometers per hour squared",
              "kilomètre par heure carrée", "kilomètres par heure carrée"),
    "kg/m3": ("kilogram per cubic meter", "kilograms per cubic meter",
              "kilogramme par mètre cube", "kilogrammes par mètre cube"),
}
NO_PLURAL = set()

_OWNERSHIP = re.compile(r"^-?\d+$")
_DECIMAL_EN = re.compile(r"^-?\d+\.\d+$")
_DECIMAL_FR = re.compile(r"^-?\d+,\d+$")
_THOUSANDS_EN = re.compile(r"^-?\d{1,3}(,\d{3})+$")
_THOUSANDS_FR = re.compile(r"^-?\d{1,3}(\.\d{3})+$")
_DECIMAL_FR_DOT = re.compile(r"^-?\d+\.\d{1,2}$")  # French text sometimes dots decimals
_ORDINAL_EN = re.compile(r"^(\d+)(st|nd|rd|th)$", re.IGNORECASE)
_ORDINAL_EN_DIGITS = re.compile(r"^(\d+)(?:st|nd|rd|th)$", re.IGNORECASE)
_ORDINAL_FR = re.compile(r"^(\d+)(?:er|ère|e|ème|eme)$", re.IGNORECASE)
_NUM_UNIT = re.compile(r"^(\d+(?:[.,]\d+)?)\s*(km/h|kWh|°C|°F|km/h2|km/s|kg/m3|[a-zA-Z%/€£$²³]+)$")

_STRIP = ".,;:!?()[]{}\"'"


def _cardinal(n: int, lang: str) -> str:
    return en_cardinal(n) if lang == "en" else fr_cardinal(n)


def _ordinal(n: int, lang: str) -> str:
    return en_ordinal(n) if lang == "en" else fr_ordinal(n)


def _digits_to_words(text: str, lang: str) -> str:
    sep = "point" if lang == "en" else "virgule"
    major = _cardinal(int(text), lang)
    return f"{major} {sep}"


def _expand_decimal(text: str, lang: str) -> str:
    if lang == "en":
        major, minor = text.split(".")
        minor_words = " ".join(_cardinal(int(d), "en") for d in minor)
        return f"{_cardinal(int(major), 'en')} point {minor_words}"
    if "," in text:
        major, minor = text.split(",")
    else:
        major, minor = text.split(".")
    minor_words = " ".join(_cardinal(int(d), "fr") for d in minor)
    return f"{_cardinal(int(major), 'fr')} virgule {minor_words}"


def _expand_thousands(text: str, lang: str) -> str:
    n = int(text.replace(",", "").replace(".", "").replace(" ", ""))
    return _cardinal(n, lang)


def _unit_word(unit: str, lang: str, plural: bool) -> str | None:
    entry = UNITS.get(unit)
    if entry is None:
        for k, v in UNITS.items():
            if k.lower() == unit.lower():
                entry, unit = v, k
                break
    if entry is None:
        entry = RATE_UNITS.get(unit)
        if entry is None:
            return None
    en_sg, en_pl, fr_sg, fr_pl = entry
    if lang == "en":
        return en_pl if plural else en_sg
    return fr_pl if plural else fr_sg


def _is_one(num_text: str) -> bool:
    try:
        return float(num_text.replace(",", ".")) == 1.0
    except ValueError:
        return False


def normalize_numbers(text: str, lang: str = "en", markers: bool = False):
    """Replace number expressions (cardinals, ordinals, decimals, units) with words.

    `lang` is the numeral language: "en" or "fr" (the host language's country
    language, not the host language itself).

    With `markers=True` returns `(text, protected)` where `protected` is the set of
    token indices the frontend must phonemize with the numeral language's own
    phonology, bypassing the code-switch lexicon (currently the am/pm letter names).
    """
    if lang not in ("en", "fr"):
        lang = "en"
    # normalise time-abbreviation spellings so "2 a.m.", "2AM", "2 am" all hit the
    # am/pm unit entries below
    text = re.sub(r"\b(\d+)\s*(?:a\.m\.|am|AM|Am)(?!\w)", r"\1am", text)
    text = re.sub(r"\b(\d+)\s*(?:p\.m\.|pm|PM|Pm)(?!\w)", r"\1pm", text)
    tokens = text.split()
    protected = set()
    out = []
    out_pos = 0  # whitespace-token position in the output stream
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        core = tok.strip(_STRIP)
        lead = tok[: len(tok) - len(tok.lstrip(_STRIP))]
        trail = tok[len(lead) + len(core):]
        replaced = None
        replaced_is_ampm = False
        # number + unit as separate tokens: "5 km"
        consumed_next = False
        m = _NUM_UNIT.match(core)
        if m and _unit_word(m.group(2), lang, True) is None:
            m = None
        if not m and _OWNERSHIP.match(core) and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            nxt_core = nxt.strip(_STRIP)
            m2 = _NUM_UNIT.match(f"{core}{nxt_core}")
            if m2 and _unit_word(m2.group(2), lang, True) is not None:
                m, consumed_next = m2, True
        if m:
            num, unit = m.group(1), m.group(2)
            if lang == "en" and _DECIMAL_EN.match(num):
                num_text = _expand_decimal(num, "en")
            elif lang == "fr" and _DECIMAL_FR.match(num):
                num_text = _expand_decimal(num, "fr")
            elif lang == "en" and _THOUSANDS_EN.match(num):
                num_text = _expand_thousands(num, "en")
            elif lang == "fr" and _THOUSANDS_FR.match(num):
                num_text = _expand_thousands(num, "fr")
            else:
                num_text = _cardinal(int(num.replace(",", "").replace(".", "")), lang)
            unit_word = _unit_word(unit, lang, not _is_one(num))
            if unit_word is not None:
                replaced = f"{num_text} {unit_word}"
                replaced_is_ampm = unit.replace(".", "") in ("am", "pm")
                if consumed_next:
                    i += 1
        elif _OWNERSHIP.match(core):
            n = int(core)
            replaced = _cardinal(n, lang)
        elif lang == "en" and _DECIMAL_EN.match(core):
            replaced = _expand_decimal(core, "en")
        elif lang == "fr" and (_DECIMAL_FR.match(core) or _DECIMAL_FR_DOT.match(core)):
            replaced = _expand_decimal(core, "fr")
        elif lang == "en" and _THOUSANDS_EN.match(core):
            replaced = _expand_thousands(core, "en")
        elif lang == "fr" and _THOUSANDS_FR.match(core):
            replaced = _expand_thousands(core, "fr")
        elif lang == "en" and (mo := _ORDINAL_EN.match(core)):
            replaced = _ordinal(int(mo.group(1)), "en")
        elif lang == "fr" and (mo := _ORDINAL_FR.match(core)):
            replaced = _ordinal(int(mo.group(1)), "fr")
        else:
            # bare unit without a number ("measured in KM"): say it in full.
            # 2+ letter units only; am/pm need a digit and stay time abbreviations.
            bare_unit = core.replace(".", "").lower()
            if len(bare_unit) >= 2 and bare_unit not in _TIME_ABBREVS:
                uw = _unit_word(bare_unit, lang, True)
                if uw is not None:
                    replaced = uw
        entry = f"{lead}{replaced}{trail}" if replaced else tok
        if replaced_is_ampm:
            n_new = len(entry.split())
            # protect the letter-name words (everything after the number itself)
            protected.update(range(out_pos + 1, out_pos + n_new))
            out_pos += n_new
        else:
            out_pos += len(entry.split())
        out.append(entry)
        i += 1
    text_out = " ".join(out)
    if markers:
        return text_out, protected
    return text_out


def generated_word_forms(lang: str = "en") -> list[str]:
    """Every word form the generators can emit for one numeral language,
    for lexicon coverage checks and baking into the codeswitch lexicons."""
    if lang not in ("en", "fr"):
        lang = "en"
    words = set()
    for n in list(range(0, 1201)) + [1_000_000, 2_500_000, 1_000_000_000]:
        words.update(_cardinal(n, lang).split())
        words.update(_ordinal(n, lang).split())
    words.update(("point", "minus") if lang == "en" else ("virgule", "moins"))
    for num in ("1", "2", "5", "21", "0"):
        for unit in list(UNITS) + list(RATE_UNITS):
            m = _NUM_UNIT.match(f"{num}{unit}")
            if m and _unit_word(unit, lang, True) is not None:
                num_text = normalize_numbers(num, lang)
                words.add(f"{num_text} {_unit_word(unit, lang, num != '1')}".strip())
    return sorted(w for w in words if w)


if __name__ == "__main__":
    tests = [
        ("5", "en"), ("21", "en"), ("99", "en"), ("100", "en"), ("101", "en"),
        ("1,234", "en"), ("1,000,000", "en"), ("2nd", "en"), ("21st", "en"),
        ("100th", "en"), ("101st", "en"), ("1000th", "en"), ("3.5", "en"),
        ("5km", "en"), ("2kg", "en"), ("90%", "en"), ("25°C", "en"), ("1km", "en"),
        ("5 km", "en"), ("80", "fr"), ("71", "fr"), ("99", "fr"), ("100", "fr"),
        ("101", "fr"), ("1er", "fr"), ("2e", "fr"), ("21e", "fr"), ("1,5", "fr"),
        ("5km", "fr"), ("200", "fr"), ("1.234.567", "fr"), ("2", "en"),
        ("3", "fr"), ("30e", "fr"), ("400e", "fr"),
    ]
    for num, lang in tests:
        print(f"{num:>14} [{lang}] -> {normalize_numbers(num, lang)}")
    print(f"\ngenerated word forms: {len(generated_word_forms())}")