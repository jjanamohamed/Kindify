"""Kindify | لُطف demo: type a comment, see what the five models decide.

    python app.py        then open http://127.0.0.1:7860

Runs the models the report evaluates (kindify_predict.py). No phrase rules override the models,
and successful runs are written to the local Run History database. The demo layer in kindify_extras.py
(input checks, cleaning, English/Franco translation and the overall answer) is NOT part of the
evaluated models.
"""
import base64
import html
import sqlite3
import threading
from pathlib import Path

import gradio as gr
from requests.exceptions import RequestException

import kindify_extras as X
import kindify_ensemble as ensemble
import kindify_contextual as contextual
from kindify_history import HistoryStore
from kindify_predict import Kindify, prep

BASE = Path(__file__).resolve().parent
LOGO = BASE / "assets" / "kindify_logo.png"

MODELS = {
    "contextual": ("Contextual Ensemble", "Experimental mix for testing"),
    "blend": ("Weighted Ensemble", "Calibrated LR, Linear SVM and S4 scores"),
    "MARBERTv2": ("MARBERTv2", "Fine-tuned transformer checkpoint"),
    "LR": ("Logistic Regression", "Hybrid TF-IDF + MARBERTv2 vectors"),
    "SVM": ("Linear SVM", "Hybrid TF-IDF + MARBERTv2 vectors"),
}
ORDER = ["MARBERTv2", "LR", "SVM", "blend", "contextual"]
BANNER = {"Toxic": "#7f1d3f", "Safe": "#16a34a", "Context-dependent": "#4c1d95", "Unsupported": "#4b5563"}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');

:root { --kf-purple:#8b5cf6; --kf-purple-dark:#6d28d9; --kf-bg:#100d1c; --kf-panel:#1c1730; --kf-border:#393052; }

.gradio-container {max-width:1120px!important;margin:auto!important;background:var(--kf-bg)!important;color:#f5f3ff!important}
body,.gradio-container {background:var(--kf-bg)!important}

#kf-header{padding:22px 0 12px}
#kf-brand{display:flex;align-items:center;justify-content:center;gap:14px;direction:ltr}
#kf-brand-text{display:flex;flex-direction:column;align-items:center;width:max-content}
#kf-logo{display:block;width:83px;height:83px;object-fit:contain;margin:0}
#kf-header h1{font-family:'Cairo',sans-serif!important;font-size:2.45rem;font-weight:800;letter-spacing:.3px;color:#c4b5fd;margin:0}
#kf-header p{color:#c4bfd4;margin:7px 0 0;font-size:1rem;text-align:center;width:100%}

#kf-input textarea{font-size:1.2rem!important;line-height:1.8!important;direction:rtl;text-align:right}

.kf-banner{border-radius:14px;padding:16px 20px;color:white;display:flex;align-items:center;justify-content:space-between;gap:12px;margin:8px 0 14px;font-weight:700}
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
.kf-translation{direction:rtl;text-align:right;background:#211a38;border:1px solid #51406f;border-radius:10px;padding:12px;margin-bottom:14px;color:#f5f3ff}
button.primary{background:var(--kf-purple)!important;border-color:var(--kf-purple)!important}
button.primary:hover{background:var(--kf-purple-dark)!important}
footer{display:none!important}
"""

EMPTY = "<div class='kf-empty'>Your classification results will appear here.</div>"
NOTE = ("<p class='kf-note'>These explanations describe each model's threshold-based decision. "
        "They are not a claim about which words caused the prediction. "
        "A Safe result does not guarantee that a comment is harmless. "
        "Input checks, cleaning, translation and the overall result are a demo layer around the models, "
        "not part of the evaluated models.</p>")


def header_html():
    logo = ""
    if LOGO.is_file():
        logo = f"<img id='kf-logo' src='data:image/png;base64,{base64.b64encode(LOGO.read_bytes()).decode()}' alt='Kindify logo'>"
    return ("<div id='kf-header'><div id='kf-brand'>"
            "<div id='kf-brand-text'><h1>Kindify | <bdi dir='rtl'>لُطف</bdi></h1>"
            "<p>Arabic dialect toxicity detection</p></div>"
            f"{logo}</div></div>")


# Models load on the first click, so the page opens quickly.
K = None
_LOCK = threading.Lock()
HISTORY = None
_HISTORY_LOCK = threading.Lock()


def get_predictor():
    global K
    with _LOCK:
        if K is None:
            K = Kindify()
    return K


def get_history():
    global HISTORY
    with _HISTORY_LOCK:
        if HISTORY is None:
            HISTORY = HistoryStore()
    return HISTORY


def word_signals(k, key, text, toxic):
    """Strongest word-level TF-IDF contributions of a linear model (LR/SVM) for this text.
    Read-only use of the saved model; the score itself comes from kindify_predict.py."""
    m = k.b["models"].get(key)
    if m is None:
        return []
    vec = k.b["word_vec"]
    names = vec.get_feature_names_out()
    row = vec.transform([prep(text, **k.b["prep"])])
    coef = m["clf"].coef_.reshape(-1)[:len(names)]
    contrib = row.multiply(coef).tocsr()
    items = sorted(zip(contrib.indices, contrib.data), key=lambda x: abs(x[1]), reverse=True)
    want = (lambda c: c > 0) if toxic else (lambda c: c < 0)
    return [str(names[i]) for i, c in items if want(c) and len(str(names[i]).strip()) >= 2][:3]


def explain_one(key, r, terms):
    score, th = r["score"], r["threshold"]
    if r["score_type"] == "probability":
        metric = f"Model probability output (not calibrated): {score:.3f}; decision threshold: {th:.3f}."
    else:
        metric = f"Decision margin: {score:+.3f}; decision boundary: {th:+.3f}."
    verdict = ("The score is at or above this model's threshold, so this model labels the input Toxic." if r["toxic"] else
               "The score is below this model's threshold, so this model labels the input Safe.")
    distance = abs(score - th)
    distance_note = (f"The score is {distance:.3f} from this model's decision threshold. This is not a calibrated confidence estimate.")
    if key in ("blend", "contextual"):
        details = ", ".join(f"{name} {v:.4f}" for name,v in r["contributions"].items())
        return f"{verdict} Weighted contributions after calibration are {details}. Their sum is the decision score."
    if terms:
        quoted = ", ".join(f"‘{t}’" for t in terms)
        evidence = (f" Strongest word-level signals supporting this decision: {quoted}." if r["toxic"] else
                    f" Strongest word-level signals pushing toward Safe: {quoted}.")
    elif key == "MARBERTv2":
        evidence = " This transformer does not expose reliable word-level reasons; the explanation is based on its score and threshold."
    else:
        evidence = " No strong readable word-level signals were found; the model also uses character and MARBERTv2 embedding features."
    return f"{verdict} {metric} {distance_note}{evidence}"


def card(key, r, terms):
    name, subtitle = MODELS[key]
    if key == "MARBERTv2":
        if K.ft_dir is not None and K.ft_dir.name == "marbert_S4":
            subtitle = "Fine-tuned S4 baseline checkpoint"
        elif K.ft_dir is not None and K.ft_dir.name == "marbert_j11":
            subtitle = "Continued-training J11 checkpoint"
    score, th = r["score"], r["threshold"]
    color = "#fb7185" if r["toxic"] else "#a78bfa"
    if r["score_type"] == "probability":
        pos, tpos = score * 100, th * 100
        label = "Weighted score" if key in ("blend", "contextual") else "Uncalibrated score"
        nums = f"<span>{label} <b>{score:.3f}</b></span><span>Threshold {th:.3f}</span>"
    else:
        pos, tpos = ((max(-2, min(2, x)) + 2) / 4 * 100 for x in (score, th))
        nums = f"<span>Margin <b>{score:+.3f}</b></span><span>Boundary {th:+.3f}</span>"
    return (f"<div class='kf-card'><h3>{html.escape(name)}</h3><div class='kf-sub'>{html.escape(subtitle)}</div>"
            f"<span class='kf-pill' style='background:{color}25;color:{color}'>{'Toxic' if r['toxic'] else 'Safe'}</span>"
            f"<div class='kf-bar'><div class='kf-fill' style='width:{pos:.1f}%;background:{color}'></div>"
            f"<div class='kf-th' style='left:calc({tpos:.1f}% - 1px)'></div></div>"
            f"<div class='kf-nums'>{nums}</div><div class='kf-explain'>{html.escape(explain_one(key, r, terms))}</div></div>")


def banner(title, detail):
    return (f"<div class='kf-banner' style='background:{BANNER[title]}'><span>Overall result: {title}</span>"
            f"<span>{html.escape(detail)}</span></div>")


def classify(text, selection="contextual"):
    status, msg = X.check_input(text or "")
    if status == "empty":
        return "<div class='kf-empty'>Enter Arabic, English, or Franco-Arabic text to begin.</div>"
    if status == "too_long":
        return "<div class='kf-empty'>Please keep the comment under 2,000 characters.</div>"
    if status == "emoji_only":
        return banner("Unsupported", "Emoji-only input: the models cannot determine its meaning without words.")
    if status != "ok":
        return banner("Unsupported", msg)
    try:
        sent, kind = X.to_arabic(X.normalize(text))
    except X.TranslationError as exc:
        return banner("Unsupported", f"Translation failed; no prediction was made. {exc}")
    if X.check_input(sent)[0] != "ok":
        return banner("Unsupported", "Nothing left to classify after translation.")
    try:
        k = get_predictor()
        # The historical S4 encoder was trained on HAYAA without emoji. Only J11, when installed, used emoji examples.
        preserve_emoji = k.ft_dir is not None and k.ft_dir.name == "marbert_j11"
        ft_sent = (X.normalize(text, keep_emoji=True) if not kind else X.preserve_emojis(sent, text)) if preserve_emoji else sent
        batch, frozen = k.predict_with_features([sent], ft_texts=[ft_sent])
        results = batch[0]
    except (ImportError, OSError, RequestException, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return f"<div class='kf-empty'>The models could not process this input: {html.escape(str(exc))}</div>"

    # A derived score must not cast a fourth vote.
    title, reason = X.overall(results)
    checkpoint = k.ft_dir.name if k.ft_dir else None
    issue = ""
    try:
        results["blend"] = ensemble.combine(results, checkpoint)
    except (ValueError, KeyError, TypeError) as exc:
        issue = f"Weighted Ensemble unavailable. {exc}"
    if selection in ("all", "contextual") and "blend" in results:
        try:
            results["contextual"] = contextual.classify(sent, frozen, results["blend"], checkpoint)
        except (ValueError, OSError, KeyError, ImportError, TypeError) as exc:
            issue = f"Contextual Ensemble unavailable. {exc}"
    if selection != "all":
        if selection not in results:
            return banner("Unsupported", issue or "Selected model unavailable.")
        results = {selection: results[selection]}
        title = "Toxic" if results[selection]["toxic"] else "Safe"
    active = ", ".join(MODELS[key][0] for key in ORDER[:3] if key in results)
    detail = f"The text needs context: {reason}." if title == "Context-dependent" else f"Available models agree: {active}."
    if selection != "all":
        detail = MODELS[selection][0]
    else:
        detail += " " + (issue or "The ensembles are shown separately.")
    history_notice = ""
    try:
        get_history().save(text, sent, kind, title, results)
    except (sqlite3.Error, OSError) as exc:
        history_notice = ("<p class='kf-note'>The prediction completed, but this run could not be saved to Run History: "
                          f"{html.escape(str(exc))}</p>")
    translation = ""
    if kind:
        translation = (f"<div class='kf-translation'><b>Arabic text used for classification (converted from {kind})</b>"
                       f"<br>{html.escape(sent)}</div>")
    cards = "".join(card(key, results[key], _safe_signals(k, key, sent, results[key]["toxic"]))
                    for key in ORDER if key in results)
    missing = ("<p class='kf-note'>No fine-tuned MARBERTv2 checkpoint (marbert_j11 or marbert_S4) was found, so only LR and SVM are shown.</p>"
               if k.ft_dir is None else "")
    return banner(title, detail) + translation + f"<div class='kf-grid'>{cards}</div>" + missing + history_notice + NOTE


def _safe_signals(k, key, sent, toxic):
    try:
        return word_signals(k, key, sent, toxic)
    except (AttributeError, KeyError, TypeError, ValueError):
        return []


def history_html():
    try:
        rows = get_history().list_runs()
    except (sqlite3.Error, OSError) as exc:
        return f"<div class='kf-empty'>Run History is unavailable: {html.escape(str(exc))}</div>"
    if not rows:
        return EMPTY
    rendered = []
    for row in rows:
        scores = " · ".join(
            f"{html.escape(MODELS.get(name, (name, '', 0))[0])}: "
            f"{'Toxic' if value['toxic'] else 'Safe'} ({value['score']:.3f}, threshold {value['threshold']:.3f})"
            for name, value in row["results"].items()
        )
        converted = (f"<div class='kf-note'>Arabic used: {html.escape(row['arabic_text'])}</div>"
                     if row["input_language"] != "Arabic" else "")
        rendered.append(
            "<div class='kf-card'>"
            f"<div class='kf-sub'>{html.escape(row['created_at'])} · {html.escape(row['input_language'])}</div>"
            f"<div>{html.escape(row['input_text'])}</div>{converted}"
            f"<p><b>{html.escape(row['overall'])}</b></p><div class='kf-note'>{scores}</div></div>"
        )
    return "<div class='kf-grid'>" + "".join(rendered) + "</div>"


with gr.Blocks(title="Kindify | Arabic Toxicity Detector") as demo:
    gr.HTML(header_html())

    with gr.Tab("About Kindify"):
        gr.Markdown(
            """## A little more kindness starts with understanding.

**Kindify | لُطف** takes a closer look at messages that might hurt, insult, or upset someone. It's designed for Arabic dialects, and can also check Franco-Arabic and English by converting them to Arabic first.

**What do the results mean?**

- **Safe:** No strong hurtful language was detected.
- **Toxic:** The wording may be insulting or hurtful.
- **Context-dependent:** The models disagree or the transformer score is close to its threshold, so the situation could change the meaning.
- **Unsupported:** There are no real words to check (only symbols, numbers, a link or one repeated letter).

The available fine-tuned checkpoint is selected from the saved model folders. This project bundle contains the S4 baseline; a J11 checkpoint is not included. Contextual Ensemble is the testing default. It can flag harmless comments more often.

Words can be tricky: dialect and context matter. Treat the result as a helpful signal, not a final verdict.

Messages are analyzed on this computer. Model files may download the first time you use them. Successful classifications are stored in the local Run History tab."""
        )

    with gr.Tab("Classify"):
        with gr.Row():
            with gr.Column(scale=5):
                box = gr.Textbox(show_label=False, lines=4, elem_id="kf-input", placeholder="اكتب تعليقك هنا...", rtl=True)
                selector = gr.Dropdown(choices=[("Compare all", "all")] + [(MODELS[key][0], key) for key in ORDER],
                                       value="contextual", label="Model", interactive=True)
                btn = gr.Button("Classify", variant="primary", size="lg")
                clear = gr.ClearButton(box, value="Clear")

        out = gr.HTML(EMPTY)

        with gr.Accordion("Compare validation metrics", open=False):
            gr.Markdown(ensemble.metric_table())
            gr.Markdown("**Separate paired validation (72 comments)** ? Contextual Ensemble detected "
                        "30 of 36 attacks with 6 false positives. Weighted Ensemble detected 5 with "
                        "0 false positives. These figures use a different sample from the table above.")
        gr.Examples([
            "السلام عليكم😊",
            "ولك انت ما بتفهم شي",
            " so stupid انت بجد",
            "واحشنييي كتيييير يا حبييييبي",
        ], inputs=box, label="Quick Picks · One-Tap Away")

        with gr.Accordion("Understanding the results", open=False):
            gr.Markdown(
                "Compare all keeps the original consensus and displays both ensembles separately. Each model compares its score with its validation threshold. The overall result is Toxic or Safe when "
                "the three original models agree and, when MARBERTv2 is loaded, its score is not close to its threshold "
                f"(within {X.CONTEXT_BAND:.0%} of the gap "
                "from the threshold to 0 or to 1); otherwise it "
                "is Context-dependent. Before the models, the text is cleaned the way HAYAA's training text already is "
                "(no diacritics, tatweel, stretched letters, emojis or invisible characters); only J11 keeps emojis. English is translated with "
                "OPUS-MT (Helsinki-NLP/opus-mt-en-ar) and Franco-Arabic is converted with a number-to-letter converter and "
                "a word list. Translation can change slang and local meaning, so review the converted text before relying on a result.")

        btn.click(classify, [box, selector], out)
        box.submit(classify, [box, selector], out)
        clear.click(lambda: EMPTY, None, out)

    with gr.Tab("Run History"):
        history_out = gr.HTML(history_html())
        refresh_history = gr.Button("Refresh history")
        refresh_history.click(history_html, None, history_out)


if __name__ == "__main__":
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(primary_hue="purple", secondary_hue="violet"),
        css=CSS,
    )
