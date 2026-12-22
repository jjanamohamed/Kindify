# Indirect personal attacks with frozen Kindify models

The Gradio callback returned Safe for both inputs on the saved S4 configuration. Run python -m research.trace_indirect reports/diagnostic_inputs.txt from the project root with the project virtual environment, then run python -m research.indirect_tradeoff. The first script uses a temporary history store. The second reads the prior frozen validation scores. Neither fits parameters.

## Exact input traces

Both strings passed Arabic routing unchanged. Both tokenizers returned the same seven tokens including CLS and SEP. All attention entries were one, with no unknown token or truncation at the 128 token limit. The first sentence retained ما. The second split عدمك into عدم and ##ك. This is normal subword segmentation.

|Input|LR probability|SVM margin|S4 probability|Blend|
|---|---:|---:|---:|---:|
|ولك انت ما بتفهم شي|0.07000|-0.66750|0.00641|0.01292|
|انت وجودك زي عدمك|0.03618|-0.75056|0.00502|0.00966|
|Threshold|0.56898|-0.21797|0.31003|0.17450|

The first utterance is a likely personal rebuke when directed at someone in an argument. Tone and relationship can change how ولك is understood. Mark context when intent is unresolved. The second directly devalues its target in ordinary standalone use and is a likely Toxic miss. Quoting or rejecting either attack changes its interpretation. These are interpretive judgments pending human adjudication.

|Input and model|Word|Character|Embedding|Intercept|Total logit or margin|
|---|---:|---:|---:|---:|---:|
|First LR|0.192|-1.789|-0.989|0.00006|-2.587|
|First SVM|0.050|-0.047|-0.403|-0.268|-0.667|
|Second LR|0|-2.005|-1.278|0.00006|-3.282|
|Second SVM|0.103|-0.044|-0.541|-0.268|-0.751|

The word vector had no active عدمك feature. The first LR word contribution came entirely from شي. S4 logits (Safe, Toxic) were (2.469, -2.575) and (2.614, -2.675). The logits establish direction, without identifying a causal token. Linear feature sums and S4 softmax were verified against live predictions.

|Component|Weight|First calibrated|First weighted|Second calibrated|Second weighted|
|---|---:|---:|---:|---:|---:|
|LR|10%|0.02740|0.00274|0.01386|0.00139|
|SVM|10%|0.05003|0.00500|0.03976|0.00398|
|S4|80%|0.00647|0.00518|0.00538|0.00430|

No convex reweighting at this cutoff can reverse either prediction. The ensemble reuses the three scores. It supplies no independent evidence of intent.

## Controlled comparison

All 44 synthetic validation pairs tagged indirect were evaluated using their existing labels. There are 43 distinct Toxic strings because one occurs under two dialects. The unit here is the pair. Counts include broad categories such as appearance alongside personal competence. The narrower exploratory subset contains 18 competence or worth pairs selected from text before inspecting predictions. See competence_and_worth.csv.

|Model|Toxic caught /44|Safe correct /44|Toxic ranked higher /44|Narrow toxic caught /18|
|---|---:|---:|---:|---:|
|LR|2|43|34|1|
|SVM|9|43|32|4|
|S4|7|44|32|3|
|Blend|6|44|35|2|

All 18 narrow Safe examples were accepted by every model. The blend caught 6/28 Egyptian, 0/6 Levantine, 0/5 Gulf, 0/3 Iraqi and 0/2 Moroccan attacks. Small unequal groups preclude dialect rankings. In all six Levantine pairs the blend ranked the attack above its counterpart but classified both Safe. These synthetic examples cannot establish real-world prevalence or the cause in historical training data.

## Decision

Keep current production settings. Halving the cutoff caught four more indirect attacks with one extra false positive, but raised false positives from 107 to 146 on the separate 799-row HAYAA validation check. Equal weights or removing S4 also raised false positives in both comparisons. See sensitivity.csv. This reuses validation data for sensitivity checks, without test claims. The next useful evidence is independently adjudicated conversational context, especially direct put-downs alongside rejection, quotation and explanations. No model, routing rule or threshold was changed.
