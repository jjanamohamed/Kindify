
import base64
import html
import json
import re
import sqlite3
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

import gradio as gr

from kindify_predict import Kindify

BASE = Path(__file__).resolve().parents[1]
LOGO = BASE / "assets" / "kindify_logo.png"
HISTORY_DB = BASE / "database" / "kindify_history.sqlite3"

MODELS = {
    "MARBERTv2": ("MARBERTv2", "Primary fine-tuned transformer", 0.764),
    "LR": ("Logistic Regression", "Hybrid TF-IDF + MARBERTv2 vectors", 0.736),
    "SVM": ("Linear SVM", "Hybrid TF-IDF + MARBERTv2 vectors", 0.734),
}
PURPLE = "#8b5cf6"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');

:root { --kf-purple:#8b5cf6; --kf-purple-dark:#6d28d9; --kf-bg:#100d1c; --kf-panel:#1c1730; --kf-border:#393052; }

.gradio-container {max-width:1120px!important;margin:auto!important;background:var(--kf-bg)!important;color:#f5f3ff!important}
body,.gradio-container {background:var(--kf-bg)!important}

#kf-header{padding:22px 0 12px}
#kf-brand{display:flex;align-items:center;justify-content:center;gap:14px;direction:ltr}
#kf-brand-text{display:flex;flex-direction:column;align-items:center;width:max-content}
#kf-logo{display:block;width:83px;height:83px;object-fit:contain;margin:0}
#kf-header h1{
    font-family:'Cairo',sans-serif!important;
    font-size:2.45rem;
    font-weight:800;
    letter-spacing:.3px;
    color:#c4b5fd;
    margin:0;
}
#kf-header p{color:#c4bfd4;margin:7px 0 0;font-size:1rem;text-align:center;width:100%}

#kf-input textarea{font-size:1.2rem!important;line-height:1.8!important;direction:rtl;text-align:right}

.kf-banner{border-radius:14px;padding:16px 20px;color:white;display:flex;align-items:center;justify-content:space-between;margin:8px 0 14px;font-weight:700}
.kf-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:13px}
.kf-card{border:1px solid var(--kf-border);border-radius:14px;padding:16px;background:var(--kf-panel);box-shadow:0 3px 12px #0003}
.kf-card h3{margin:0;color:#f5f3ff;font-size:1.08rem}.kf-sub{color:#b8afcf;font-size:.82rem;margin:4px 0 12px}
.kf-pill{display:inline-block;padding:6px 13px;border-radius:999px;font-weight:700}
.kf-bar{position:relative;height:10px;border-radius:7px;background:#393052;margin:14px 0 7px;overflow:visible}
.kf-fill{height:100%;border-radius:7px}.kf-th{position:absolute;top:-5px;width:2px;height:20px;background:#fff}
.kf-nums{display:flex;justify-content:space-between;gap:8px;color:#ddd6f3;font-size:.8rem;flex-wrap:wrap}
.kf-explain{color:#e9e3f7;font-size:.88rem;line-height:1.55;margin-top:12px;border-top:1px solid var(--kf-border);padding-top:10px}
.kf-note{color:#b8afcf;font-size:.82rem;line-height:1.55}
.kf-empty{color:#c4bfd4;text-align:center;padding:26px;border:1px dashed #625481;border-radius:14px}
.kf-translation{direction:rtl;text-align:right;background:#211a38;border:1px solid #51406f;border-radius:10px;padding:12px;color:#f5f3ff}
button.primary{background:var(--kf-purple)!important;border-color:var(--kf-purple)!important}
button.primary:hover{background:var(--kf-purple-dark)!important}
footer{display:none!important}
"""


def db():
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(HISTORY_DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
        original_text TEXT NOT NULL, classified_text TEXT NOT NULL,
        language TEXT NOT NULL, translation TEXT, results_json TEXT NOT NULL,
        overall TEXT NOT NULL)""")
    conn.commit()
    return conn


_EMOJI_CODEPOINT_RE = re.compile(
    r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2300-\u23FF]"
)
_EMOJI_SUPPORT_CHARS = {"\u200d", "\ufe0e", "\ufe0f", "\u20e3"}
_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_FRANCO_HINTS = {
    "ana", "enta", "enti", "eh", "fein", "fen", "keda", "mesh", "msh",
    "3ayez", "3ayza", "3ayz", "3am", "3amel", "3amla", "3andy", "3andak",
    "3aleh", "bokra", "delwa2ty", "5alas", "khalas", "ma3lesh", "3shan",
    "3ashan", "ezay", "ezzay", "leh", "hwa", "heya", "homma", "kont",
    "makanesh", "makontsh", "3aref", "3arfa", "3ayzin", "3andi", "3aleik",
    "3alek", "3ala", "feeh", "kollo", "kol", "mara", "btboz", "donya",
    "malaksh", "lazma", "gamed", "gedan", "gameel", "3asal", "5ayeb",
    "amal", "ghby", "8aby", "ghabi", "ghaby", "3nt",
}


def normalize_input(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = _INVISIBLE_RE.sub("", text)
    text = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", text)
    text = re.sub(r"(?<=[\u0600-\u06ff])[.·](?=[\u0600-\u06ff])", "", text)
    if re.fullmatch(r"(?:[A-Za-z]\s+){2,}[A-Za-z]", text.strip()):
        text = re.sub(r"\s+", "", text.strip())
    return text.strip()


def is_repeated_noise(text):
    normalized = normalize_input(text).replace(" ", "")
    if re.fullmatch(r"ه{4,}", normalized):
        return False
    return bool(re.search(r"([\u0621-\u064a])\1{9,}", normalized) or
                re.fullmatch(r"([A-Za-z])\1{9,}", normalized, flags=re.IGNORECASE))


_AMBIGUOUS_SARCASM_PATTERNS = (
    r"الله\s+عليك.*(?:عبقري|زمانك|نابغه)",
    r"واضح\s+انك.*(?:نابغه|عبقري|ذكي).*(?:فعلا)?",
    r"يا\s+سلام.*(?:الذوق|الاخلاق|الذكاء|العبقريه)",
    r"مثال\s+يحتذ[ىي]",
    r"مفيش\s+منك\s+اتنين",
    r"انت\s+مزعج",
    r"محدش\s+قال.*(?:غبي|وحش|فاشل)",
)


def is_ambiguous_sarcasm(text):
    normalized = normalize_input(text)
    normalized = re.sub(r"[أإآٱ]", "ا", normalized).replace("ة", "ه").replace("ى", "ي")
    if re.search(r"محدش\s+قال.*(?:غبي|وحش|فاشل)", normalized) and not re.search(
        r"(?:بس|لكن).*?(?:غبي|وحش|فاشل|حمار|حقير)", normalized
    ):
        return True
    if re.search(r"(?:مش\s+موجود|بوظ|دمر|ملوش\s+لازمه|غبي|حمار|فاشل|حقير|خرا)", normalized):
        return False
    return any(re.search(pattern, normalized) for pattern in _AMBIGUOUS_SARCASM_PATTERNS)


def is_non_toxic_advice(text):
    normalized = normalize_input(text)
    normalized = re.sub(r"[أإآٱ]", "ا", normalized).replace("ة", "ه").replace("ى", "ي")
    return bool(re.search(
        r"(?:متعملش|ماتعملش|لا\s+تجعل|لا\s+تكن)\s+(?:انت\s+)?(?:نفسك\s+)?(?:احمق|غبي|فاشل)",
        normalized,
    ))


def looks_like_franco(text):
    """Recognize common Egyptian Franco spellings without loading language models."""
    text = normalize_input(text)
    words = {word.lower() for word in re.findall(r"[A-Za-z0-9]+", text)}
    if words & _FRANCO_HINTS:
        return True
    return bool(re.search(r"(?i)(?:[a-z]*[2356789][a-z]+|[a-z]+[2356789][a-z]*)", text))


def header_html():
    logo = ""
    if LOGO.is_file():
        image_data = base64.b64encode(LOGO.read_bytes()).decode("ascii")
        logo = f"<img id='kf-logo' src='data:image/png;base64,{image_data}' alt='Kindify logo'>"
    return (
        f"<div id='kf-header'><div id='kf-brand'>"
        f"<div id='kf-brand-text'><h1>Kindify | <bdi dir='rtl'>لُطف</bdi></h1>"
        "<p>Arabic dialect toxicity detection</p></div>"
        f"{logo}</div></div>"
    )


def is_emoji_only(text):
    """True only when every non-space character belongs to an emoji sequence."""
    found_emoji = bool(_EMOJI_CODEPOINT_RE.search(text))
    if not found_emoji:
        return False
    for char in text:
        if char.isspace() or char in _EMOJI_SUPPORT_CHARS:
            continue
        code = ord(char)
        if (0x1F000 <= code <= 0x1FAFF or 0x2600 <= code <= 0x27BF or
                0x2300 <= code <= 0x23FF or 0x1F1E6 <= code <= 0x1F1FF or
                0x1F3FB <= code <= 0x1F3FF or code == 0x0023 or
                code == 0x002A or 0x0030 <= code <= 0x0039):
            continue
        return False
    return True


def input_language(text):
    """Translate English, transliterate Franco, and pass Arabic/emoji directly."""
    if is_repeated_noise(text) or _URL_RE.fullmatch(str(text).strip()):
        return "Unsupported", "", ""
    text = normalize_input(text)
    has_arabic = bool(re.search(r"[\u0600-\u06ff]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))

    if not has_arabic and not has_latin:
        if is_emoji_only(text):
            return "Emoji", text, ""
        return "Unsupported", "", ""

    if has_arabic and not has_latin:
        return "Arabic", text, ""

    latin_letters = re.sub(r"[^A-Za-z]", "", text)
    if not has_arabic and len(latin_letters) < 2:
        return "Unsupported", "", ""

    try:
        from kindify_translation import convert_to_arabic
        converted, details = convert_to_arabic(text)
    except Exception as exc:
        raise RuntimeError(
            "The free language models could not be loaded or used. Connect to the internet "
            "once to download them, check README.md, and try again. Technical detail: "
            f"{exc}"
        ) from exc
    if has_arabic:
        return "Code-switching", converted, "converted"
    if details["franco"]:
        return "Franco-Arabic", converted, "converted"
    return "English", converted, "converted"


def explain_one(key, result):
    toxic = result["toxic"]
    score, threshold = result["score"], result["threshold"]
    if result["score_type"] == "probability":
        metric = f"Toxicity probability: {score:.3f}; decision threshold: {threshold:.3f}."
        distance = score - threshold
    else:
        metric = f"Decision margin: {score:+.3f}; decision boundary: {threshold:+.3f}."
        distance = score - threshold
    verdict = "The score is at or above this model's threshold, so this model labels the input Toxic." if toxic else \
              "The score is below this model's threshold, so this model labels the input Safe."
    confidence = "The score is close to the threshold, so this result is borderline." if abs(distance) < 0.08 else \
                 "The score is separated from the threshold for this model."
    evidence_key = "positive_terms" if toxic else "negative_terms"
    evidence = result.get(evidence_key, [])
    if evidence:
        terms = ", ".join(f"‘{item['term']}’" for item in evidence[:3])
        evidence_text = (f" Strongest word-level signals supporting this decision: {terms}."
                         if toxic else f" Strongest word-level signals pushing toward Safe: {terms}.")
    elif key == "MARBERTv2":
        evidence_text = " This transformer does not expose reliable word-level reasons in the current app; the explanation is based on its score and threshold."
    else:
        evidence_text = " No strong readable word-level signals were found; the model also uses character and MARBERTv2 embedding features."
    return f"{verdict} {metric} {confidence}{evidence_text}"


def card(key, result):
    name, subtitle, f1 = MODELS[key]
    score, threshold = result["score"], result["threshold"]
    toxic = result["toxic"]
    color = "#fb7185" if toxic else "#a78bfa"
    if result["score_type"] == "probability":
        pos, threshold_pos = score * 100, threshold * 100
        nums = f"<span>Probability <b>{score:.3f}</b></span><span>Threshold {threshold:.3f}</span>"
    else:
        pos = (max(-2, min(2, score)) + 2) / 4 * 100
        threshold_pos = (max(-2, min(2, threshold)) + 2) / 4 * 100
        nums = f"<span>Margin <b>{score:+.3f}</b></span><span>Boundary {threshold:+.3f}</span>"
    verdict = "Toxic" if toxic else "Safe"
    explanation = html.escape(explain_one(key, result))
    return (f"<div class='kf-card'><h3>{html.escape(name)}</h3><div class='kf-sub'>{html.escape(subtitle)}</div>"
            f"<span class='kf-pill' style='background:{color}25;color:{color}'>{verdict}</span>"
            f"<div class='kf-bar'><div class='kf-fill' style='width:{pos:.1f}%;background:{color}'></div>"
            f"<div class='kf-th' style='left:calc({threshold_pos:.1f}% - 1px)'></div></div>"
            f"<div class='kf-nums'>{nums}</div><div class='kf-explain'>{explanation}</div>"
            f"<div class='kf-sub'>Reported test Toxic F1: {f1:.3f}</div></div>")


def classify(text):
    if not text or not text.strip():
        return "<div class='kf-empty'>Enter Arabic, English, or Franco-Arabic text to begin.</div>"
    original = text.strip()
    if len(original) > 2000:
        return "<div class='kf-empty'>Please keep the comment under 2,000 characters.</div>"
    try:
        language, model_text, mode = input_language(original)
    except RuntimeError as exc:
        return f"<div class='kf-empty'>{html.escape(str(exc))}</div>"
    if language == "Unsupported":
        return "<div class='kf-empty'>Please enter supported Arabic, English, Franco-Arabic, or emoji text.</div>"
    if len(original) < 2 and language != "Emoji":
        return "<div class='kf-empty'>The input is too short to classify reliably. Please enter a longer comment.</div>"
    if language == "Emoji":
        overall = "Context-dependent" if re.search(r"[\U0001F921\U0001F480]", original) else "Safe"
        color = "#4c1d95"
        try:
            conn = db()
            conn.execute("INSERT INTO runs(created_at,original_text,classified_text,language,translation,results_json,overall) VALUES(?,?,?,?,?,?,?)",
                         (datetime.now().astimezone().isoformat(timespec="seconds"), original, model_text,
                          language, None, "{}", overall))
            conn.commit()
            conn.close()
        except Exception:
            pass
        return (f"<div class='kf-banner' style='background:{color}'><span>Overall result: {overall}</span>"
                "<span>Emoji-only input</span></div>")
    try:
        predictor = get_predictor()
        results = predictor.predict([model_text])[0]
    except Exception as exc:
        return f"<div class='kf-empty'>The models could not process this input: {html.escape(str(exc))}</div>"
    count = len(results)
    if not count:
        return "<div class='kf-empty'>No classification model is currently available.</div>"
    context_hint = None
    if is_non_toxic_advice(model_text):
        context_hint = "Safe"
    elif normalize_input(model_text) in {"حمار", "زبالة"}:
        context_hint = "Context-dependent"
    elif re.fullmatch(r"ه{4,}", normalize_input(original)):
        context_hint = "Safe"
    elif is_ambiguous_sarcasm(model_text):
        context_hint = "Context-dependent"
    if "MARBERTv2" in results:
        primary_result = results["MARBERTv2"]
        primary = primary_result["toxic"]
        borderline = abs(primary_result["score"] - primary_result["threshold"]) < 0.12
        overall = context_hint or ("Context-dependent" if borderline else ("Toxic" if primary else "Safe"))
        banner_color = "#7f1d3f" if overall == "Toxic" else "#4c1d95"
        comparison = [v["toxic"] for k, v in results.items() if k != "MARBERTv2"]
        disagreement = " The comparison models disagree with MARBERTv2." if any(x != primary for x in comparison) else ""
        if overall == "Context-dependent":
            banner = (f"<div class='kf-banner' style='background:{banner_color}'><span>Overall result: {overall}</span>"
                      "<span>The text needs context or is near the model threshold.</span></div>")
        else:
            banner = (f"<div class='kf-banner' style='background:{banner_color}'><span>Primary result: MARBERTv2 — {overall}</span>"
                      f"<span>Fine-tuned transformer{disagreement}</span></div>")
    else:
        overall = context_hint or "MARBERTv2 unavailable"
        banner = ("<div class='kf-banner' style='background:#6b4b1f'><span>Primary result unavailable: MARBERTv2</span>"
                  "<span>LR and SVM are comparison results only, not replacements.</span></div>")
    ordered_results = sorted(results.items(), key=lambda item: ["MARBERTv2", "LR", "SVM"].index(item[0]))
    cards = "".join(card(key, value) for key, value in ordered_results)
    missing = ("<p class='kf-note'>The fine-tuned MARBERTv2 checkpoint is not present. The LR and SVM cards below are comparison-only results. "
               "Run the included Colab fine-tuning notebook to recreate the project checkpoint and enable the primary result.</p>") if "MARBERTv2" not in results else ""
    note = ("<p class='kf-note'>These explanations describe each model's threshold-based decision. "
            "They are not word-level evidence or a claim about which words caused the prediction. "
            "A Safe result does not guarantee that a comment is harmless.</p>")
    translation_html = ""
    translated_display = ""
    if mode == "converted":
        safe_translation = html.escape(model_text)
        label = "Arabic text converted for classification"
        translation_html = f"<div class='kf-translation'><b>{label}</b><br>{safe_translation}</div>"
        translated_display = model_text
    try:
        conn = db()
        conn.execute("INSERT INTO runs(created_at,original_text,classified_text,language,translation,results_json,overall) VALUES(?,?,?,?,?,?,?)",
                     (datetime.now().astimezone().isoformat(timespec="seconds"), original, model_text,
                      language, translated_display or None, json.dumps(results, ensure_ascii=False), overall))
        conn.commit()
        conn.close()
    except Exception:
        pass
    return banner + translation_html + f"<div class='kf-grid'>{cards}</div>" + missing + note


def load_history():
    """Return every saved run, newest first (no arbitrary 100-run limit)."""
    conn = db()
    rows = conn.execute(
        "SELECT id, created_at, original_text, language, overall FROM runs ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return [[r[0], r[1].replace("T", " ")[:19], r[2], r[3], r[4]] for r in rows]


def history_choices():
    """Build human-readable run choices so users never need to type an ID."""
    conn = db()
    rows = conn.execute(
        "SELECT id, created_at, original_text, language, overall FROM runs ORDER BY id DESC"
    ).fetchall()
    conn.close()
    choices = []
    for run_id, created_at, original, language, overall in rows:
        preview = " ".join((original or "").split())
        if len(preview) > 75:
            preview = preview[:72] + "..."
        label = f"#{run_id} | {created_at.replace('T', ' ')[:19]} | {overall} | {preview}"
        choices.append((label, str(run_id)))
    return choices


def clear_history():
    conn = db()
    conn.execute("DELETE FROM runs")
    conn.commit()
    conn.close()
    return load_history(), gr.update(choices=history_choices(), value=None), "Run history cleared."


def restore_run(run_id):
    if not run_id:
        return "", "Select a run ID first."
    conn = db()
    row = conn.execute("SELECT original_text, classified_text, language, translation, results_json, overall FROM runs WHERE id=?", (int(run_id),)).fetchone()
    conn.close()
    if not row:
        return "", "Run not found."
    original, classified, language, translation, results_json, overall = row
    results = json.loads(results_json)
    if overall == "Context-dependent":
        content = ("<div class='kf-banner' style='background:#4c1d95'><span>Overall result: Context-dependent</span>"
                   "<span>Interpret the message with its conversational context.</span></div>")
    elif not results:
        color = "#7f1d3f" if overall == "Toxic" else "#4c1d95"
        content = f"<div class='kf-banner' style='background:{color}'><span>Overall result: {overall}</span><span>Emoji-only input</span></div>"
    elif "MARBERTv2" in results:
        primary = results["MARBERTv2"]["toxic"]
        color = "#7f1d3f" if overall == "Toxic" else "#4c1d95"
        verdict = overall
        content = f"<div class='kf-banner' style='background:{color}'><span>Primary result: MARBERTv2 — {verdict}</span><span>Fine-tuned transformer</span></div>"
    else:
        content = "<div class='kf-banner' style='background:#6b4b1f'><span>MARBERTv2 unavailable</span><span>LR/SVM are comparison-only</span></div>"
    if translation:
        content += f"<div class='kf-translation'><b>Arabic text used for classification</b><br>{html.escape(translation)}</div>"
    content += "<div class='kf-grid'>" + "".join(card(k, v) for k, v in sorted(results.items(), key=lambda item: ["MARBERTv2", "LR", "SVM"].index(item[0]))) + "</div>"
    content += "<p class='kf-note'>Explanations describe each model's threshold decision, not word-level evidence.</p>"
    return original, content


# Load prediction models only when the user clicks Classify.
K = None
MODEL_ERROR = ""
_MODEL_LOCK = threading.Lock()


def get_predictor():
    global K, MODEL_ERROR
    if K is not None:
        return K
    with _MODEL_LOCK:
        if K is not None:
            return K
        try:
            K = Kindify()
            MODEL_ERROR = ""
        except Exception as exc:
            MODEL_ERROR = str(exc)
            raise RuntimeError(MODEL_ERROR) from exc
    return K


def classify_safe(text):
    return classify(text)


with gr.Blocks(title="Kindify | Arabic Dialect Classifier") as demo:
    gr.HTML(header_html())

    with gr.Tab("About Kindify"):
        gr.Markdown(
            """## A little more kindness starts with understanding.

**Kindify | لُطف** takes a closer look at messages that might hurt, insult, or upset someone. It’s designed for Arabic dialects, and can also check Franco-Arabic and English by converting them to Arabic first.

**What do the results mean?**

- **Safe:** No strong hurtful language was detected.
- **Toxic:** The wording may be insulting or hurtful.
- **Context-dependent:** The tone or situation could change the meaning.

Words can be tricky: dialect and sarcasm matter. Treat the result as a helpful signal, not a final verdict.

Messages are analyzed on this computer once the required models are available. Model files may download the first time you use them. Run history is saved on this computer."""
        )

    with gr.Tab("Classify"):
        with gr.Row():
            with gr.Column(scale=5):
                box = gr.Textbox(show_label=False, lines=4, elem_id="kf-input", placeholder="اكتب تعليقك هنا...", rtl=True)                
                btn = gr.Button("Classify", variant="primary", size="lg")
                clear = gr.ClearButton(box, value="Clear")

        out = gr.HTML("<div class='kf-empty'>Your classification results will appear here.</div>")

        gr.Examples([
            "السلام عليكم😊",
            "ولك انت ما بتفهم شي",
            " so stupid انت بجد",
            "واحشنييي كتيييير يا حبييييبي",
        ], inputs=box, label="Quick Picks · One-Tap Away")

        with gr.Accordion("Understanding the results", open=False):
            gr.Markdown("Each model compares its score with its validation threshold. Scores close to the threshold are shown as Context-dependent. Kindify supports Arabic dialect, English translation, and Franco-Arabic transliteration. Translation and transliteration can change slang, sarcasm, and local meaning, so review converted text before relying on a result.")

        btn.click(classify_safe, box, out)
        box.submit(classify_safe, box, out)

        clear.click(
            lambda: "<div class='kf-empty'>Your classification results will appear here.</div>",
            None,
            out 
        )

    with gr.Tab("Run history"):
        gr.Markdown("Your previous runs are saved locally on this computer. All saved runs are listed below.")

        history = gr.Dataframe(
            headers=["Run ID", "Date and time", "Original input", "Input type", "Result"],
            datatype=["number", "str", "str", "str", "str"],
            value=load_history,
            interactive=False,
            wrap=True
        )

        selected_run = gr.Dropdown(
            label="Choose a previous run to reopen",
            choices=history_choices(),
            value=None,
            interactive=True,
            filterable=True,
            info="Select a run by date, result, or text preview.",
        )

        with gr.Row():
            reopen = gr.Button("Reopen run", variant="primary")
            refresh = gr.Button("Refresh history")
            wipe = gr.Button("Clear history", variant="stop")

        reopened_input = gr.Textbox(label="Original input", interactive=False)
        reopened_result = gr.HTML()
        history_status = gr.Markdown()

        refresh.click(
            lambda: (load_history(), gr.update(choices=history_choices(), value=None)),
            None,
            [history, selected_run]
        )

        wipe.click(clear_history, None, [history, selected_run, history_status])
        reopen.click(restore_run, selected_run, [reopened_input, reopened_result])


if __name__ == "__main__":
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(primary_hue="purple", secondary_hue="violet"),
        css=CSS,
    )
 

