# Changelog

All notable changes to the Africa-TTS inference frontend and tooling.

## [0.6.2] — Offline deployment guide and refreshed lexicon

- Added `docs/OFFLINE.md` covering offline, embedded and on-device deployment across
  Python, the native `libaudiocpp` C API, `audiocpp_cli`, sherpa-onnx and the optional
  Africa-TTS Server.
- Rewrote `docs/AUDIO_CPP.md` with current CLI usage, prebuilt archives and a tested
  in-process C API example.
- Refreshed the bundled English code-switch lexicon.

## [0.6.1] — Codeswitch engine moved to africa-g2p 0.4.0

- `africa_tts.frontend` now delegates code-switching to **africa-g2p 0.4.0**
  (French lexicon, host-vocabulary protection, initialism spelling, time
  abbreviations all live in the G2P library — every africa-g2p consumer
  inherits them). The bundled lexicon files are removed from this package.
- Dependency: `africa-g2p[english]>=0.4.0,<0.5`.

## [0.6.0] — Frontend: French code-switching, numbers, punctuation, abbreviations

### Added

- **French code-switching** (`africa_tts/frontend.py`, `africa_tts/data/codeswitch_fr.tsv.gz`):
  embedded French words and phrases in African-language text are detected by longest-match
  phrase lookup and phonemized with espeak-ng French, mirroring the existing English
  code-switching. Lexicon: 179,433 entries built from
  [AfriSpeech/africa-nouns](https://huggingface.co/datasets/AfriSpeech/africa-nouns) `all_fr`
  (frequency-gated: singles ≥ 100, multiword ≥ 100) **union**
  [wordfreq](https://github.com/rspeer/wordfreq) French (zipf ≥ 3.0) so verb forms and
  function words (`a promis`, `travaille`) are covered, plus unaccented aliases and
  number words. Host-region tie-breaking: phrases present in both lexicons resolve in
  favour of the language tied to the host's country (`FRANCOPHONE_LANGS`, 26 languages
  derived from the training-manifest countries).

- **Number-to-words** (`africa_tts/numbers.py`): pure-Python expansion of numbers in
  text — cardinals, ordinals (`21st` → twenty-first, `1er`/`2e` → premier/deuxième),
  decimals (`3.5` → three point five / trois virgule cinq, locale-aware separators),
  and units of measurement (`5km`, `2kg`, `90%`, `25°C`, `km/h`, `$`, `€` with correct
  plurals). The numeral language follows the host language's country: English in
  anglophone countries, French in francophone ones. No `num2words` dependency.

- **Initialism spelling** (`africa_tts/numbers.py:spell_abbreviations`, wired into
  `frontend.py`): all-caps initialisms are spelled letter-by-letter with English
  letter names (`ALPHABET_IPA`) as one continuous IPA chunk - `USA` / `U.S.A` /
  `U.S.A.` -> ju-ɛs-ej, `U.K` / `U.K.` -> ju-kej, `FAQ` -> ɛf-ej-kju, `CEO`, `BBC`,
  ... Dotted and undotted forms both work, with or without the trailing stop.
  **AM/PM** route through the same mapping (`2am` -> ejɛm, `5pm` -> piɛm) for every
  input spelling (`2am`, `2 am`, `2a.m.`, `2 a.m.`, `2 AM`), and their tokens are
  marked protected so code-switch lexicon entries can never capture them.

- **Bare units said in full** (`africa_tts/numbers.py`): unit tokens without a
  number expand to words, case-insensitively - `measured in KM` / `km` ->
  kilometers, `2 kg` / `2 KG` -> kilograms. 2+ letter units only (a lone `m` or
  `g` stays a letter), and `am`/`pm` are excluded so "I am" never becomes letters.

- **Punctuation & capitalization restoration** (`africa_tts/punctuation.py`, optional):
  [AfriPunctCap](https://huggingface.co/AfriSpeech/afri-punct-cap) (XLM-R, two heads)
  served from the **INT8-dynamic-quantized ONNX** build on CPU — restores commas,
  sentence periods, question marks and capitalization in raw unpunctuated input across
  African languages. ~10 ms per sentence on CPU, so GPU inference is unaffected.
  Enable per call: `to_ipa(text, lang, restore_punct=True)`.

### Changed

- `frontend.to_ipa(text, lang)` gains optional keyword arguments (`numbers=True`,
  `restore_punct=False`) — existing call sites are unchanged.
- French is now a supported host language (`to_ipa(text, "f")`): per-word espeak-fr,
  matching how the French training data was phonemized.

### Notes

- Code-switching, numbers and punctuation are **inference-side only**: the released
  models are untouched, so nothing can regress. The French stretch of a Twi sentence
  comes out French-accented but approximate — the model was never trained on French.
- Demo/research scripts and listening samples live under `runs/` (not committed).
