"""Free local English/Franco-Arabic conversion for Kindify.

Models are cached in memory after their first use. English is sent directly to
OPUS-MT; Arabizi/Franco is sent to the contextual Qwen transliterator.
"""
import re
import threading
from functools import lru_cache

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    MarianTokenizer,
)

FRANCO_MODEL_ID = "medievalo/Qwen2.5-1.5B-Arabizi-MSA-Transliterator"
EN_AR_MODEL_ID = "Helsinki-NLP/opus-mt-en-ar"

_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_LATIN_SPAN_RE = re.compile(r"[A-Za-z][A-Za-z '\u2019.,!?;:()\-]*[A-Za-z]|[A-Za-z]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_FRANCO_WORDS = {
    "ana": "انا", "enta": "انت", "ente": "انت", "enti": "انتي",
    "int": "انت", "3nt": "انت", "ya": "يا", "eh": "ايه", "eih": "ايه",
    "8aby": "غبي", "ghby": "غبي", "ghabi": "غبي", "ghaby": "غبي",
    "awi": "اوي", "7mar": "حمار", "malaksh": "ملكش", "lazma": "لازمة",
    "rabena": "ربنا", "y5alek": "يخليك", "3a2l": "عقل", "5ara": "خرا",
    "da": "ده", "el": "ال", "al": "ال", "mesh": "مش", "msh": "مش",
    "bt": "بت", "efham": "افهم", "fahm": "فاهم", "7aga": "حاجة",
    "haga": "حاجة", "kol": "كل", "koll": "كل", "mara": "مرة",
    "btboz": "بتبوظ", "donya": "دنيا", "3asal": "عسل", "7abibi": "حبيبي",
    "habibi": "حبيبي", "gameel": "جميل", "gamel": "جميل", "5ayeb": "خايب",
    "khaieb": "خايب", "amal": "امل", "3amel": "عامل", "3am": "عم",
    "3ayez": "عايز", "3ayza": "عايزة", "aroo7": "اروح", "fein": "فين",
    "leh": "ليه", "keda": "كده", "gamed": "جامد", "gedan": "جدا",
    "ba7eb": "بحب", "bt2ool": "بتقول", "2ool": "قول", "3ayz": "عايز",
}
_FRANCO_HINTS = {
    "ana", "enta", "enti", "eh", "fein", "fen", "keda", "mesh", "msh",
    "3ayez", "3ayza", "3ayz", "3am", "3amel", "3amla", "3andy", "3andak",
    "3aleh", "bokra", "delwa2ty", "5alas", "khalas", "ma3lesh", "3shan",
    "3ashan", "ezay", "ezzay", "leh", "hwa", "heya", "homma", "kont",
    "makanesh", "makontsh", "3ayez", "3ayza", "3aref", "3arfa", "3ayzin",
    "3andak", "3andi", "3aleik", "3alek", "3ashan", "3ala", "feeh",
    "kollo", "kol", "mara", "btboz", "donya", "malaksh", "lazma",
    "gamed", "gedan", "gameel", "3asal", "5ayeb", "amal", "ghby",
    "8aby", "ghabi", "ghaby", "3nt",
}

_LOCK = threading.Lock()
_franco_tokenizer = _franco_model = None
_translation_tokenizer = _translation_model = None


def looks_like_franco(text):
    """Heuristic routing only; the model performs the actual transliteration."""
    words = {word.lower() for word in _WORD_RE.findall(text)}
    if words & _FRANCO_HINTS:
        return True
    # Franco numerals must be embedded in a word (e.g. 3ayez, 7abibi).
    return bool(re.search(r"(?i)(?:[a-z]*[2356789][a-z]+|[a-z]+[2356789][a-z]*)", text))


def _load_franco():
    global _franco_tokenizer, _franco_model
    if _franco_model is not None:
        return _franco_tokenizer, _franco_model
    with _LOCK:
        if _franco_model is None:
            # Never make a classification request wait on a multi-gigabyte model
            # download; the fast local transliteration fallback handles common
            # Arabizi if the optional model is not already cached.
            tokenizer = AutoTokenizer.from_pretrained(FRANCO_MODEL_ID, local_files_only=True)
            use_cuda = torch.cuda.is_available()
            kwargs = {"low_cpu_mem_usage": True}
            if use_cuda:
                kwargs["torch_dtype"] = torch.float16
                kwargs["device_map"] = "auto"
            model = AutoModelForCausalLM.from_pretrained(FRANCO_MODEL_ID, local_files_only=True, **kwargs)
            if not use_cuda:
                model.to("cpu")
            model.eval()
            _franco_tokenizer, _franco_model = tokenizer, model
    return _franco_tokenizer, _franco_model


def _load_translation():
    global _translation_tokenizer, _translation_model
    if _translation_model is not None:
        return _translation_tokenizer, _translation_model
    with _LOCK:
        if _translation_model is None:
            # Transformers 5 no longer maps this Marian model's config through
            # AutoTokenizer, so load the model-specific tokenizer explicitly.
            tokenizer = MarianTokenizer.from_pretrained(EN_AR_MODEL_ID)
            model = AutoModelForSeq2SeqLM.from_pretrained(EN_AR_MODEL_ID)
            if torch.cuda.is_available():
                model.to("cuda")
            model.eval()
            _translation_tokenizer, _translation_model = tokenizer, model
    return _translation_tokenizer, _translation_model


@lru_cache(maxsize=256)
def _transliterate_segment(segment):
    try:
        tokenizer, model = _load_franco()
    except (OSError, ValueError):
        return _fallback_transliterate(segment)
    messages = [
        {
            "role": "system",
            "content": (
                "Convert only Egyptian/Arabic Arabizi (Franco-Arabic) words written "
                "with Latin letters or numerals into Arabic script. Preserve the "
                "original meaning, dialect, negation, insults, and tone. Keep genuine "
                "English words, names, numbers, punctuation, and spacing unchanged. "
                "Do not translate English. Do not soften or censor the text. Return "
                "only the converted text."
            ),
        },
        {"role": "user", "content": segment},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=min(48, max(12, len(segment))),
            num_beams=1,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.05,
        )
    converted = tokenizer.decode(
        generated[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    ).strip()
    if not converted:
        raise RuntimeError("The Franco model returned an empty result.")
    return converted


def _fallback_transliterate(segment):
    """Fast, offline word-level Arabizi fallback for common Egyptian spellings."""
    text = re.sub(r"([A-Za-z])\1{2,}", r"\1", segment.lower(), flags=re.IGNORECASE)
    tokens = re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", text)
    output = []
    for token in tokens:
        key = token.lower()
        if key in _FRANCO_WORDS:
            output.append(_FRANCO_WORDS[key])
            continue
        if not re.search(r"[A-Za-z0-9]", token):
            output.append(token)
            continue
        # Approximate transliteration for unseen tokens; users can review the
        # converted text before relying on the classifier's result.
        word = key.replace("gh", "غ").replace("kh", "خ").replace("sh", "ش")
        word = word.replace("th", "ث").replace("dh", "ذ").replace("ch", "تش")
        char_map = {"2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "غ", "9": "ص",
                    "b": "ب", "t": "ت", "g": "ج", "d": "د", "r": "ر", "z": "ز", "s": "س",
                    "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه",
                    "w": "و", "y": "ي", "a": "ا", "e": "ي", "i": "ي", "o": "و", "u": "و",
                    "x": "كس", "c": "ك", "p": "ب", "v": "ف"}
        output.append("".join(char_map.get(char, char) for char in word))
    converted = "".join(output)
    converted = re.sub(r"ال\s+", "ال", converted)
    converted = re.sub(r"بت\s+افهم", "بتفهم", converted)
    converted = re.sub(r"\s+", " ", converted).strip()
    return converted


@lru_cache(maxsize=256)
def _translate_segment(segment):
    tokenizer, model = _load_translation()
    leading = segment[:len(segment) - len(segment.lstrip())]
    trailing = segment[len(segment.rstrip()):]
    content = segment.strip()
    if not content:
        return segment
    inputs = tokenizer(
        ">>ara<< " + content, return_tensors="pt", truncation=True, max_length=512
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=min(96, max(16, len(content) // 2 + 8)),
            num_beams=4,
            do_sample=False,
            use_cache=True,
        )
    translated = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
    if not _ARABIC_RE.search(translated):
        raise RuntimeError("English translation did not produce Arabic text; input was not classified.")
    return leading + translated + trailing


def _translate_remaining_english(text):
    """Translate English spans left unchanged by Qwen; retain Franco/name tokens."""
    def replace(match):
        value = match.group(0)
        if looks_like_franco(value):
            return value
        translated = _translate_segment(value)
        return translated

    return _LATIN_SPAN_RE.sub(replace, text)


def convert_to_arabic(text):
    """Return converted text and flags indicating which conversion paths ran."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text is empty.")

    pieces = re.split(r"([\u0600-\u06ff]+)", text)
    output = []
    franco_used = False
    english_used = False

    for piece in pieces:
        if not piece:
            continue
        if _ARABIC_RE.search(piece) or not _LATIN_RE.search(piece):
            output.append(piece)
            continue

        if looks_like_franco(piece):
            converted = _transliterate_segment(piece)
            franco_used = franco_used or bool(_ARABIC_RE.search(converted))
            before = converted
            converted = _translate_remaining_english(converted)
            english_used = english_used or converted != before
            output.append(converted)
        else:
            # Clear English goes directly to OPUS; Qwen is not loaded or called.
            output.append(_translate_segment(piece))
            english_used = True

    result = "".join(output).strip()
    if not _ARABIC_RE.search(result):
        raise RuntimeError("Conversion did not produce Arabic text.")

    return result, {"franco": franco_used, "english": english_used}

