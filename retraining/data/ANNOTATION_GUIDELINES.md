# Kindify Arabic toxicity annotation guide

## Labels

- **Toxic (1):** targeted insult, degrading abuse, directed threat, harassment, or bullying. Include indirect wording when the target and hostile intent are clear from the available context.
- **Safe (0):** neutral, positive, product/service/policy criticism, disagreement, constructive feedback, harmless jokes, or a mention of offensive words without endorsing or directing them at a target.
- **Context:** sarcasm, quoted/reported speech, negation, joking threats, dialect idioms, or audience/target are not clear from the item. Use this instead of guessing; context cases do not enter binary training/evaluation without adjudication.
- **Uncertain:** meaning or dialect cannot be interpreted reliably. Exclude from binary training and resolve with a dialect-competent reviewer.

## Decision procedure

1. Read the complete comment and available preceding/following context. Do not label from an isolated keyword.
2. Identify the target (person, group, idea, product, or no target) and whether the comment attacks or threatens that target.
3. Preserve scope: negation, conditionality, quotation, reported speech, speaker stance, sarcasm, and who is being addressed can reverse the interpretation.
4. Treat criticism of an idea, service, institution, or public claim as Safe unless it also attacks a person/group.
5. Interpret dialect expressions with a reviewer fluent in that dialect. Franco-Arabic numerals and spelling variants do not change the rule.
6. If two readings remain plausible, choose Context/Uncertain and write what information is missing. Do not resolve ambiguity with model scores, word lists, or a majority vote that ignores the written rationale.

## Review protocol

Two reviewers annotate independently and record label, confidence (1–5), dialect competence, and a short rationale. A third reviewer adjudicates disagreements. Preserve original text, source/revision, split, key hash, and both initial decisions. `approved` changes only after reviewer sign-off. Conflicting HAYAA labels and the historical decision queue remain excluded until approval. Do not redistribute HAYAA text outside its license terms.

For a new independent evaluation set, collect unseen real comments with permission and source provenance. Freeze the file before model evaluation; do not use it for training, threshold selection, or prompt/rule design. Keep synthetic examples separately marked and reported.
