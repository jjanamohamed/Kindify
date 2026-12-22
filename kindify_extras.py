"""Kindify demo layer (Phase J): input handling around the evaluated models in kindify_predict.py.

This is NOT part of the evaluated models. It only prepares the input and summarises the three verdicts:
- normalize():   cleans input the way HAYAA was already cleaned. HAYAA's training text contains no tatweel,
                 diacritics, invisible characters, 3+ repeated letters, emojis or Latin letters (log step 76),
                 so removing them makes demo input look like training input.
- check_input(): "Unsupported" for input with no real words; "emoji only" for emoji-only input.
- to_arabic():   English -> Arabic (local OPUS-MT model) and Franco/Arabizi -> Arabic (rules + word list).
- overall():     Toxic / Safe when the models agree clearly; Context-dependent when they disagree or MARBERTv2 is
                 close to its threshold. Based only on model scores, never on phrase lists.
The 140-case Extreme Testing Suite was not used to design any rule here; it is a final test only.
"""
import re
import threading
import unicodedata
from pathlib import Path
from requests.exceptions import RequestException

AR = "ء-ي"
_INVISIBLE = re.compile("[​-‏‪-‮⁠﻿]")
_DIACRITICS_TATWEEL = re.compile("[ً-ٰٟـ]")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_BARE_DOMAIN = re.compile(r"(?i)(?<![@\w])(?:[\w-]+\.)+(?:com|org|net|edu|gov|io|co|me|info|eg|sa|ae)(?:/\S*)?")
_MENTION = re.compile(r"@[A-Za-z0-9_]+")
_LATIN_WORD = re.compile(r"[A-Za-z0-9']*[A-Za-z][A-Za-z0-9']*")
_LATIN_SPAN = re.compile(r"[A-Za-z0-9'][A-Za-z0-9' ,.!?-]*[A-Za-z0-9'!?]|[A-Za-z]")
CONTEXT_BAND = 0.30        # MARBERTv2 is "close" if its score lies in the 30% of the gap to 0 or 1 nearest its threshold


# ------------------------------------------------------------------ normalize
_SPACED_LETTERS = re.compile(f"(?<!\\S)(?:[{AR}] +){{2,}}[{AR}](?!\\S)")


def normalize(text, keep_emoji=False, *, robust=True):
    """keep_emoji=True is for the retrained MARBERTv2 (J10b), which was trained on emoji tweets."""
    x = unicodedata.normalize("NFKC", str(text))            # presentation forms (ﻏﺒﻲ), full-width Latin (Ｇｈｂｙ)
    x = _INVISIBLE.sub("", x)
    x = _DIACRITICS_TATWEEL.sub("", x)
    if not keep_emoji:
        x = _EMOJI.sub(" ", x)
    x = re.sub(f"(?<=[{AR}])[.·_\\-](?=[{AR}])", "", x)      # غ.ب.ي -> غبي
    x = _SPACED_LETTERS.sub(lambda m: m.group().replace(" ", ""), x)   # غ ب ي -> غبي (3+ single letters)
    x = re.sub("ه{3,}", "هه", x)                              # laughter kept as هه
    x = re.sub(f"([{AR}])\\1{{2,}}", r"\1", x)                # stretched letters: 3+ -> 1
    x = re.sub(r"([A-Za-z])\1{2,}", r"\1", x)                 # entaaa -> enta
    x = re.sub(r"\s+", " ", x).strip()
    if robust:
        x = restore_letters(x)
    return x


def restore_letters(x):
    """Arabic keyboard variants and separated single letters only."""
    run = r"(?<!\w)(?:[\u0621-\u064a][\s.*_\u00b7/\u0640-]+){2,}[\u0621-\u064a](?!\w)"
    x = re.sub(run, lambda m: re.sub(r"[^\u0621-\u064a]", "", m[0]), x)
    return x.translate(str.maketrans("\u06a9\u06cc", "\u0643\u064a"))


def preserve_emojis(converted_text, original_text):
    """Append input emoji to translated text for the emoji-aware MARBERT checkpoint."""
    marks = _EMOJI.findall(str(original_text))
    return normalize(f"{converted_text} {' '.join(marks)}", keep_emoji=True) if marks else normalize(converted_text, keep_emoji=True)


# ------------------------------------------------------------------ check_input
def check_input(text):
    """Returns (status, message). status: 'empty', 'too_long', 'unsupported', 'emoji_only' or 'ok'."""
    raw = (text or "").strip()
    if not raw:
        return "empty", "Type a comment above and press Classify."
    if len(raw) > 2000:
        return "too_long", "Please keep the comment under 2,000 characters."
    has_emoji = bool(_EMOJI.search(raw))
    no_metadata = _MENTION.sub(" ", _BARE_DOMAIN.sub(" ", _URL.sub(" ", raw)))
    x = normalize(no_metadata)
    letters = re.findall(f"[{AR}A-Za-z]", x)
    if not letters:
        if has_emoji:
            return "emoji_only", "Emoji only: our models were trained on text without emojis, so they cannot judge it."
        return "unsupported", "No words found (only numbers, symbols or a link), so there is nothing to classify."
    distinct = set(letters)
    if distinct == {"ه"}:
        return "ok", ""                                         # laughter is real text
    # letters before stretched letters are collapsed; NFKC so presentation forms (ﻏﺒﻲ) count too
    raw_letters = re.findall(f"[{AR}A-Za-z]", unicodedata.normalize("NFKC", no_metadata)) or letters
    top = max(raw_letters.count(c) for c in set(raw_letters))
    if len(raw_letters) >= 6 and top / len(raw_letters) >= 0.8:
        return "unsupported", "Mostly one repeated letter (keyboard mashing), so there is nothing to classify."
    if len(letters) < 2 or len(distinct) == 1:
        return "unsupported", "Too short or a single repeated letter, so there is nothing to classify."
    return "ok", ""


# ------------------------------------------------------------------ Franco / Arabizi
# General everyday Egyptian/Levantine Franco vocabulary (not taken from the test suite).
FRANCO_WORDS = {
    "ma3andesh": "\u0645\u0639\u0646\u062f\u064a\u0634", "ma3ndesh": "\u0645\u0639\u0646\u062f\u064a\u0634",
    "mafeish": "\u0645\u0641\u064a\u0634", "moosh": "\u0645\u0634",
    "ana": "انا", "enta": "انت", "inta": "انت", "ent": "انت", "int": "انت", "enti": "انتي", "inti": "انتي",
    "howa": "هو", "huwa": "هو", "heya": "هي", "hiya": "هي", "e7na": "احنا", "ehna": "احنا", "ento": "انتو",
    "homma": "هما", "ya": "يا", "el": "ال", "al": "ال", "da": "ده", "dah": "ده", "deh": "ده", "di": "دي", "dy": "دي",
    "mesh": "مش", "msh": "مش", "mish": "مش", "mafeesh": "مفيش", "mafish": "مفيش", "eh": "ايه", "eih": "ايه",
    "leh": "ليه", "keda": "كده", "kda": "كده", "ezay": "ازاي", "ezzay": "ازاي", "fein": "فين", "fen": "فين",
    "feen": "فين", "emta": "امتى", "meen": "مين", "min": "مين", "aywa": "ايوه", "la": "لا", "la2": "لا",
    "kol": "كل", "koll": "كل", "kollo": "كله", "ba3d": "بعد", "2abl": "قبل", "3ashan": "عشان", "3shan": "عشان",
    "3ala": "على", "3and": "عند", "3andy": "عندي", "ma3": "مع", "ma3aya": "معايا", "men": "من", "fe": "في",
    "fi": "في", "wala": "ولا", "bas": "بس", "kaman": "كمان", "awi": "اوي", "awy": "اوي", "gedan": "جدا",
    "khales": "خالص", "5ales": "خالص", "tamam": "تمام", "kwayes": "كويس", "kwayyes": "كويس", "helw": "حلو",
    "7elw": "حلو", "gamed": "جامد", "gameel": "جميل", "gamil": "جميل", "wehesh": "وحش", "w7esh": "وحش",
    "7abibi": "حبيبي", "habibi": "حبيبي", "7abibti": "حبيبتي", "rabena": "ربنا", "rabbena": "ربنا",
    "allah": "الله", "shokran": "شكرا", "3afwan": "عفوا", "sabah": "صباح", "masa2": "مساء", "el5eir": "الخير",
    "5eir": "خير", "mabsoot": "مبسوط", "za3lan": "زعلان", "3ayez": "عايز", "3ayza": "عايزة", "3awez": "عاوز",
    "3aref": "عارف", "3arfa": "عارفة", "fahem": "فاهم", "fahm": "فاهم", "efham": "افهم", "2ool": "قول",
    "bt2ool": "بتقول", "3amel": "عامل", "a3mel": "اعمل", "aroo7": "اروح", "ro7": "روح", "ta3ala": "تعالى",
    "bokra": "بكرة", "delwa2ty": "دلوقتي", "nas": "ناس", "donya": "دنيا", "7aga": "حاجة", "haga": "حاجة",
    "mara": "مرة", "bet": "بت", "walad": "ولد", "sa7bi": "صاحبي", "3asal": "عسل", "amar": "قمر", "2amar": "قمر",
    "ba7ebak": "بحبك", "ba7ebek": "بحبك", "ba7eb": "بحب", "lazem": "لازم", "lazma": "لازمة", "3a2l": "عقل",
    "malaksh": "ملكش", "ghaby": "غبي", "ghabi": "غبي", "8aby": "غبي", "7mar": "حمار", "7omar": "حمار",
    "kalb": "كلب", "7ayawan": "حيوان", "zbala": "زبالة", "5ara": "خرا", "fashel": "فاشل", "5ayeb": "خايب",
    "3abeet": "عبيط", "ahbal": "اهبل", "a7bal": "اهبل", "wesekh": "وسخ", "7a2eer": "حقير", "amal": "امل",
    # J10b: more general everyday words (Egyptian, Levantine, Gulf); chosen without looking at the test suite
    "ahlan": "اهلا", "marhaba": "مرحبا", "salam": "سلام", "ezayak": "ازيك", "ezayek": "ازيك", "keefak": "كيفك",
    "kifak": "كيفك", "kefik": "كيفك", "shlonak": "شلونك", "wallahi": "والله", "wallah": "والله", "inshallah": "انشاءالله",
    "mashallah": "ماشاءالله", "yalla": "يلا", "khalas": "خلاص", "5alas": "خلاص", "ma3lesh": "معلش", "m3lsh": "معلش",
    "sa7": "صح", "sah": "صح", "ghalat": "غلط", "8alat": "غلط", "kteer": "كتير", "ktir": "كتير", "shwaya": "شوية",
    "shway": "شوي", "abadan": "ابدا", "dayman": "دايما", "lessa": "لسه", "lesa": "لسه", "ba2a": "بقى", "kan": "كان",
    "kanet": "كانت", "hayb2a": "هيبقى", "momken": "ممكن", "momkn": "ممكن", "badi": "بدي", "baddi": "بدي",
    "abi": "ابي", "ab8a": "ابغى", "abgha": "ابغى", "3arif": "عارف", "shoof": "شوف", "shouf": "شوف", 
    "esma3": "اسمع", "2olt": "قلت", "2oltlak": "قلتلك", "bet2ol": "بتقول", "bey2ool": "بيقول", "e3mel": "اعمل",
    "ra7": "راح", "rayeh": "رايح", "geet": "جيت", "akl": "اكل",
    "shoghl": "شغل", "beit": "بيت", "bait": "بيت", "madrasa": "مدرسة", "game3a": "جامعة", "sa7by": "صاحبي",
    "sa7bti": "صاحبتي", "ommak": "امك", "abook": "ابوك", "akhoya": "اخويا", "o5ty": "اختي", "ragel": "راجل",
    "rgala": "رجالة", "banat": "بنات", "wlad": "ولاد", 
    "3eib": "عيب", "7aram": "حرام", "ya3ni": "يعني", "yaany": "يعني", "tayeb": "طيب", "tyb": "طيب",
    "msh3aref": "مش عارف", "zay": "زي", "zai": "زي", "henak": "هناك", "hena": "هنا", 
    "kalam": "كلام", "ra2y": "رأي", "so2al": "سؤال", "moshkela": "مشكلة", "sebny": "سيبني", "seebak": "سيبك",
}
# Character rules, longest first (Egyptian conventions: 3=ع, 7=ح, 5=خ, 2=ء, 8=غ, 9=ق, g=ج).
_CHARS = [("sh", "ش"), ("ch", "ش"), ("kh", "خ"), ("gh", "غ"), ("th", "ث"), ("dh", "ذ"), ("ee", "ي"), ("oo", "و"),
          ("ou", "و"), ("3'", "غ"), ("2", "ء"), ("3", "ع"), ("5", "خ"), ("6", "ط"), ("7", "ح"), ("8", "غ"), ("9", "ق"),
          ("b", "ب"), ("t", "ت"), ("g", "ج"), ("j", "ج"), ("h", "ه"), ("d", "د"), ("r", "ر"), ("z", "ز"), ("s", "س"),
          ("f", "ف"), ("q", "ق"), ("k", "ك"), ("l", "ل"), ("m", "م"), ("n", "ن"), ("w", "و"), ("y", "ي"), ("p", "ب"),
          ("v", "ف"), ("x", "كس"), ("c", "ك"), ("u", "و"), ("o", "و"), ("i", "ي"), ("e", ""), ("a", "")]
_FRANCO_DIGIT = re.compile(r"[a-z][2356789]|[2356789][a-z]", re.I)


def _franco_word(w):
    lw = w.lower()
    if lw in FRANCO_WORDS:
        return FRANCO_WORDS[lw]
    out, i = [], 0
    while i < len(lw):
        for src, dst in _CHARS:
            if lw.startswith(src, i):
                if src in ("a", "e", "i", "o", "u") and i == 0:
                    dst = "ا"                                   # word-initial vowel
                elif src == "a" and i == len(lw) - 1:
                    dst = "ة"                                   # final -a (feminine ending)
                elif src == "a" and re.fullmatch(r"[a-z]", lw[i + 1:]) is not None:
                    dst = "ا"                                   # long vowel in the last syllable: 7mar -> حمار
                out.append(dst); i += len(src); break
        else:
            i += 1
    return "".join(out)


def looks_franco(span):
    words = [w.lower() for w in _LATIN_WORD.findall(span)]
    if any(_FRANCO_DIGIT.search(w) for w in words) or sum(w in FRANCO_WORDS for w in words) >= max(1, len(words) // 2):
        return True
    # one word with no real vowel (ghby, 7mr): English words almost always have one
    return len(words) == 1 and not re.search("[aeiou]", words[0])


def _convert_latin_span(span):
    """Convert Franco tokens and translate English runs separately in mixed spans."""
    tokens = list(_LATIN_WORD.finditer(span))
    out, kinds, cursor, i = [], set(), 0, 0
    while i < len(tokens):
        franco = looks_franco(tokens[i].group())
        j = i + 1
        while j < len(tokens) and looks_franco(tokens[j].group()) == franco and re.fullmatch(
                r"\s+", span[tokens[j - 1].end():tokens[j].start()]):
            j += 1
        start, end = tokens[i].start(), tokens[j - 1].end()
        out.append(span[cursor:start])
        run = span[start:end]
        if franco:
            conv = " ".join(_franco_word(tokens[k].group()) for k in range(i, j)).strip()
            if not re.search(f"[{AR}]", conv):
                raise TranslationError("Franco-Arabic conversion produced no Arabic text.")
            kinds.add("Franco")
        else:
            conv = _english_to_arabic(run)
            kinds.add("English")
        out.append(conv)
        cursor, i = end, j
    out.append(span[cursor:])
    return "".join(out), kinds


# ------------------------------------------------------------------ English (local OPUS-MT, loaded on first use)
_MT, _LOCK = {}, threading.Lock()


class TranslationError(RuntimeError):
    """Translation failed or produced no usable Arabic text."""


def _translation_artifact_paths():
    """Return cached tokenizer/model snapshots, preferring Safetensors for weights."""
    from huggingface_hub.constants import HF_HUB_CACHE
    snapshots = Path(HF_HUB_CACHE) / "models--Helsinki-NLP--opus-mt-en-ar" / "snapshots"
    dirs = sorted((p for p in snapshots.glob("*") if p.is_dir()),
                  key=lambda p: p.stat().st_mtime, reverse=True) if snapshots.is_dir() else []
    tokenizer = next((p for p in dirs if all((p / name).is_file() for name in
                     ("tokenizer_config.json", "source.spm", "target.spm", "vocab.json"))), None)
    model = next((p for p in dirs if (p / "config.json").is_file() and
                  (p / "model.safetensors").is_file()), None)
    if model is None:
        model = next((p for p in dirs if (p / "config.json").is_file() and
                      (p / "pytorch_model.bin").is_file()), None)
    return tokenizer, model


def _english_to_arabic(span):
    with _LOCK:
        if not _MT:
            from transformers import MarianMTModel, MarianTokenizer
            name = "Helsinki-NLP/opus-mt-en-ar"
            tok_path, model_path = _translation_artifact_paths()
            # Prefer local artifacts and avoid Hub metadata retries when cached files
            # are complete. A failed load must not publish a partial translator.
            if tok_path and model_path:
                tok = MarianTokenizer.from_pretrained(str(tok_path), local_files_only=True)
                model = MarianMTModel.from_pretrained(
                    str(model_path), local_files_only=True,
                    use_safetensors=(model_path / "model.safetensors").is_file(),
                ).eval()
            else:
                tok = MarianTokenizer.from_pretrained(name)
                model = MarianMTModel.from_pretrained(name).eval()
            _MT.update(tok=tok, model=model)
    import torch
    # A sentence-shaped input (capital letter, final period) and greedy decoding gave the
    # cleanest output for short fragments; beam search repeated words ("نفسك نفسك ...").
    s = span.strip().rstrip(".!?,")
    s = s[:1].upper() + s[1:] + "."
    with torch.no_grad():
        out = _MT["model"].generate(**_MT["tok"]([s], return_tensors="pt"), num_beams=1,
                                    max_new_tokens=3 * len(s.split()) + 8)
    ar = _MT["tok"].decode(out[0], skip_special_tokens=True)
    ar = re.sub(r"[^\w\s؀-ۿ]", " ", ar)                     # stray "-", "...", quotes
    ar = re.sub(r"[A-Za-z]+", " ", ar)                                 # untranslated leftovers
    ar = re.sub(r"\b(\S+)(?:\s+\1\b)+", r"\1", ar)                     # "جداً جداً" -> "جداً"
    ar = re.sub(r"\s+", " ", ar).strip()
    if not re.search(f"[{AR}]", ar):
        raise TranslationError("English translation did not produce Arabic text.")
    return ar


def to_arabic(text):
    """Returns (arabic_text, what_happened). Arabic-only text is returned unchanged."""
    if re.fullmatch(r"(?:[A-Za-z] +){2,}[A-Za-z]", text.strip()):    # G H B Y -> GHBY
        text = text.replace(" ", "")
    spans = list(_LATIN_SPAN.finditer(text))
    spans = [s for s in spans if re.search("[A-Za-z]", s.group())]
    if not spans:
        return text, None
    kinds, out, last = set(), [], 0
    for s in spans:
        seg = s.group().strip(" ,.-")
        try:
            # Ambiguous spellings only when the Latin span is isolated in Arabic.
            aliases = {"mosh": "\u0645\u0634", "machi": "\u0645\u0627\u0634\u064a"}
            if seg.lower() in aliases and re.search(f"[{AR}]", text):
                conv, detected = aliases[seg.lower()], {"Franco"}
            else:
                conv, detected = _convert_latin_span(seg)
            kinds.update(detected)
        except TranslationError:
            raise
        except (ImportError, OSError, RequestException, RuntimeError, ValueError, KeyError, TypeError) as exc:
            language = "Franco-Arabic" if looks_franco(seg) else "English"
            raise TranslationError(f"{language} conversion failed: {exc}") from exc
        out.append(text[last:s.start()]); out.append(" " + conv + " "); last = s.end()
    out.append(text[last:])
    res = re.sub(r"\s+", " ", "".join(out)).strip()
    res = re.sub(r"(^|\s)ال\s+(?=\S)", r"\1ال", res)                  # el 3a2l -> العقل
    return normalize(res), " and ".join(sorted(kinds))                # drops the diacritics MT adds


# ------------------------------------------------------------------ overall verdict
def near_threshold(score, threshold, band=CONTEXT_BAND):
    """True if a probability score is within `band` of the gap between its threshold and 0 or 1."""
    room = (1 - threshold) if score >= threshold else threshold
    return abs(score - threshold) < band * room


def overall(results):
    """Toxic / Safe if the models agree and MARBERTv2 is not close to its threshold; otherwise Context-dependent.

    "Close" is relative to the room on each side of the threshold: above it, within CONTEXT_BAND x (1 - threshold);
    below it, within CONTEXT_BAND x threshold. A fixed distance does not work for a high threshold: with the
    retrained model's 0.845, a fixed 0.15 left only scores of 0.995 and above as a clear Toxic.
    """
    if not results:
        return "Context-dependent", "no trained model produced a result"
    votes = [v["toxic"] for v in results.values()]
    reasons = []
    if len(set(votes)) > 1:
        reasons.append(f"the models disagree ({sum(votes)} of {len(votes)} say Toxic)")
    m = results.get("MARBERTv2")
    if m and near_threshold(m["score"], m["threshold"]):
        reasons.append(f"MARBERTv2's score ({m['score']:.2f}) is close to its threshold ({m['threshold']:.2f})")
    if reasons:
        return "Context-dependent", "; ".join(reasons)
    return ("Toxic", "all models agree") if votes[0] else ("Safe", "all models agree")
