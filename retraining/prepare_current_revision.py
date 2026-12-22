"""Prepare a separate, leakage-checked experiment from pinned current HAYAA.

This never edits the original parquet/CSV files and never applies unapproved labels.
It removes all accessible conflicting train keys, matched but unapproved historical
decision hashes, and challenge-near rows from every HAYAA split. It adds only reviewed
pair-training rows after split, boundary, test-overlap and challenge-overlap checks.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "retraining" / "data"
REVISION = "0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370"
RAW = DATA / f"hayaa_source_{REVISION}"
AUDIT = DATA / f"hayaa_decision_semantic_review_{REVISION}.csv"
CONFLICTS = DATA / f"hayaa_current_snapshot_conflicts_unreviewed_{REVISION}.csv"
PAIRS = DATA / "pairs_all.csv"
PAIR_AUDIT = DATA / "pairs_semantic_audit.csv"
CHALLENGE = ROOT / "retraining" / "challenge"
OUT = DATA / f"current_revision_experiment_{REVISION}"


def dup_key(value: str) -> str:
    """Exact M2/M3 duplicate key; this key is only used for cleaning/leakage checks."""
    x = str(value)
    x = re.sub(r"http\S+|@\w+", "", x)
    x = re.sub("[\u064b-\u0652\u0670\u0640]", "", x)
    x = re.sub("[\u0623\u0625\u0622\u0671]", "ا", x).replace("ى", "ي").replace("ة", "ه")
    x = re.sub(r"[^\w]|_", "", x)
    return re.sub(r"(.)\1+", r"\1", x)


def near_challenge(frame: pd.DataFrame, references: list[str], cutoff: float = 0.35) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunked 3-gram Jaccard against inspected challenge/development text."""
    hv = HashingVectorizer(analyzer="char", ngram_range=(3, 3), binary=True, norm=None,
                           alternate_sign=False, lowercase=False, n_features=2**20,
                           dtype=np.float32)
    ref = hv.transform([str(x) for x in references])
    ref_n = np.asarray(ref.getnnz(axis=1)).reshape(-1)
    flags = np.zeros(len(frame), dtype=bool)
    best = np.zeros(len(frame), dtype=np.float32)
    best_id = np.full(len(frame), -1, dtype=np.int32)
    values = frame.text.fillna("").astype(str).tolist()
    for start in range(0, len(values), 5000):
        end = min(start + 5000, len(values))
        x = hv.transform(values[start:end])
        inter = (x @ ref.T).toarray()
        x_n = np.asarray(x.getnnz(axis=1)).reshape(-1, 1)
        union = x_n + ref_n.reshape(1, -1) - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        arg = sim.argmax(axis=1)
        mx = sim[np.arange(len(arg)), arg]
        best[start:end] = mx
        best_id[start:end] = arg
        flags[start:end] = mx >= cutoff
        if start and start % 50000 == 0:
            print(f"challenge overlap scan: {end:,}/{len(values):,}")
    return flags, best, best_id


def nearest_jaccard(texts: list[str], references: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Chunked exact 3-gram Jaccard for a small auxiliary set against a large split."""
    hv = HashingVectorizer(analyzer="char", ngram_range=(3, 3), binary=True, norm=None,
                           alternate_sign=False, lowercase=False, n_features=2**20,
                           dtype=np.float32)
    x = hv.transform([str(x) for x in texts])
    x_n = np.asarray(x.getnnz(axis=1)).reshape(-1, 1)
    best = np.zeros(len(texts), dtype=np.float32)
    best_index = np.full(len(texts), -1, dtype=np.int64)
    for start in range(0, len(references), 5000):
        ref = hv.transform([str(x) for x in references[start:start + 5000]])
        r_n = np.asarray(ref.getnnz(axis=1)).reshape(1, -1)
        inter = (x @ ref.T).toarray()
        union = x_n + r_n - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        idx = sim.argmax(axis=1)
        local = sim[np.arange(len(idx)), idx]
        improve = local > best
        best[improve] = local[improve]
        best_index[improve] = start + idx[improve]
    return best, best_index


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = {s: RAW / f"{s}.parquet" for s in ("train", "val", "test")}
    if not all(p.is_file() for p in files.values()):
        raise FileNotFoundError(f"Expected all three pinned source parquets under {RAW}")
    raw = {s: pd.read_parquet(p, columns=["text", "label", "source"]) for s, p in files.items()}
    for split, df in raw.items():
        df["split"] = {"val": "validation"}.get(split, split)
        df["key"] = df.text.map(dup_key)
        df["text"] = df.text.fillna("").astype(str)
        df["label"] = df.label.astype("int8")
        if not set(df.label.unique()).issubset({0, 1}):
            raise ValueError(f"Unexpected labels in {split}: {df.label.unique()}")
    train, val, test = raw["train"], raw["val"], raw["test"]
    test_keys = set(test.loc[test.key.ne(""), "key"])
    val = val.loc[~val.key.isin(test_keys) | val.key.eq("")].copy()
    val_keys = set(val.loc[val.key.ne(""), "key"])
    train = train.loc[~train.key.isin(test_keys | val_keys) | train.key.eq("")].copy()
    conflicts = set(train.loc[train.key.ne("")].groupby("key").label.nunique().loc[lambda x: x > 1].index)
    conflict_rows_removed = int(train.key.isin(conflicts).sum())
    train = train.loc[~train.key.isin(conflicts) | train.key.eq("")].copy()
    train = train.loc[~train.key.duplicated() | train.key.eq("")].copy()
    clean = pd.concat([train, val, test], ignore_index=True)

    # Recovered historical decisions have text for 65 current-snapshot hashes, all unapproved.
    decision_map = pd.read_csv(AUDIT, encoding="utf-8-sig")
    decisions = set(decision_map.key_md5.dropna().astype(str))
    conflict_rows = pd.read_csv(CONFLICTS, encoding="utf-8-sig")
    reviewed_conflict_keys = {dup_key(x) for x in conflict_rows.text.fillna("").astype(str) if dup_key(x)}
    clean["key_md5"] = clean.key.map(lambda x: hashlib.md5(x.encode("utf-8")).hexdigest() if x else "")
    matched_decision = clean.key_md5.isin(decisions)
    unreviewed_conflict_match = clean.key.isin(reviewed_conflict_keys)

    heldout = pd.read_csv(CHALLENGE / "heldout_200.csv", encoding="utf-8-sig")
    development = pd.read_csv(CHALLENGE / "development_40.csv", encoding="utf-8-sig")
    refs = heldout.text.astype(str).tolist() + development.text.astype(str).tolist()
    independent_path = CHALLENGE / "independent_eval_annotated.csv"
    independent_eval_rows = 0
    if independent_path.is_file():
        independent = pd.read_csv(independent_path, encoding="utf-8-sig")
        if not {"text", "label", "dialect", "category"}.issubset(independent.columns):
            raise ValueError("independent_eval_annotated.csv requires text,label,dialect,category columns")
        independent = independent.loc[independent.text.notna() & independent.text.astype(str).str.strip().ne("")]
        independent_eval_rows = len(independent)
        refs += independent.text.astype(str).tolist()
    near_flag, near_score, near_id = near_challenge(clean, refs)
    clean["challenge_max_jaccard"] = near_score
    clean["challenge_reference_id"] = near_id
    clean["excluded_unapproved_decision"] = matched_decision
    clean["excluded_unreviewed_conflict"] = unreviewed_conflict_match
    clean["excluded_challenge_near_duplicate"] = near_flag
    train_mask = clean.split.eq("train")
    train_exclude = train_mask & (matched_decision | unreviewed_conflict_match)
    exclusions = clean.loc[train_exclude | (train_mask & near_flag), ["split", "label", "source", "text", "key", "key_md5",
                                           "challenge_max_jaccard", "challenge_reference_id",
                                           "excluded_unapproved_decision", "excluded_unreviewed_conflict",
                                           "excluded_challenge_near_duplicate"]]
    exclusions.to_csv(OUT / "excluded_training_rows.csv", index=False, encoding="utf-8-sig")
    clean.loc[near_flag, ["challenge_max_jaccard", "challenge_reference_id"]].to_csv(
        OUT / "excluded_challenge_near_rows_all_splits.csv", index=True, encoding="utf-8-sig")
    clean = clean.loc[~(train_exclude | near_flag)].copy()

    # Pair preflight: every pair has one row per label, a single group/split, and the
    # two independently confirmed reversals are in the requested orientation.
    pairs = pd.read_csv(PAIRS, encoding="utf-8-sig")
    audit_pairs = pd.read_csv(PAIR_AUDIT, encoding="utf-8-sig")
    assert pairs.pair_id.nunique() == 494 and len(pairs) == 988
    assert pairs.groupby("pair_id").label.agg(["count", "nunique"]).eq([2, 2]).all().all()
    assert pairs.groupby("pair_id").split.nunique().max() == 1
    assert pairs.groupby("group").split.nunique().max() == 1
    assert pairs.groupby("pair_id").label.apply(lambda s: set(s) == {0, 1}).all()
    assert pairs.groupby("pair_id").split.first().value_counts().to_dict() == {"train": 346, "validation": 74, "test": 74}
    for pid in (460, 461):
        q = pairs[pairs.pair_id == pid].set_index("label").text
        assert "حيوان" in q.loc[1] if pid == 460 else "نصابين" in q.loc[1]
        assert q.loc[0] != q.loc[1]
    boundary_ids = set(audit_pairs.loc[audit_pairs.manual_audit_status == "boundary_review_recommended", "pair_id"].astype(int))
    audit_pairs.loc[audit_pairs.pair_id.isin(boundary_ids)].to_csv(
        OUT / "pair_boundary_review_queue.csv", index=False, encoding="utf-8-sig")
    pair_train = pairs.loc[pairs.split.eq("train") & ~pairs.pair_id.isin(boundary_ids)].copy()
    pair_train_rows_before_filters = int(len(pair_train))
    # Only train-split pairs enter training. Exclude any pair that resembles a challenge
    # item or a native held-out HAYAA record; never move examples between splits.
    pair_near, pair_score, pair_ref = near_challenge(pair_train, refs)
    pair_train["challenge_max_jaccard"] = pair_score
    pair_train["challenge_reference_id"] = pair_ref
    heldout_rows = clean.loc[clean.split.ne("train")]
    heldout_keys = set(heldout_rows.loc[heldout_rows.key.ne(""), "key"])
    pair_train["key"] = pair_train.text.map(dup_key)
    pair_train["leaks_to_hayaa_eval"] = pair_train.key.isin(heldout_keys)
    pair_eval_near, pair_eval_ref = nearest_jaccard(pair_train.text.astype(str).tolist(),
                                                     heldout_rows.text.astype(str).tolist())
    pair_train["hayaa_eval_max_jaccard"] = pair_eval_near
    pair_train["hayaa_eval_nearest_row"] = pair_eval_ref
    hayaa_train = clean.loc[clean.split.eq("train"), ["key", "label"]].drop_duplicates("key")
    train_labels = dict(zip(hayaa_train.key, hayaa_train.label))
    pair_train["overlaps_hayaa_train"] = pair_train.key.isin(train_labels)
    pair_train["conflicting_hayaa_train_label"] = [
        (k in train_labels and int(train_labels[k]) != int(y)) for k, y in zip(pair_train.key, pair_train.label)
    ]
    pair_train["excluded_row_candidate"] = (pair_near | pair_train.leaks_to_hayaa_eval.to_numpy() |
                                               pair_train.overlaps_hayaa_train.to_numpy() |
                                               (pair_eval_near >= 0.35))
    # Keep pairs atomic: if either member leaks or is too close to held-out data,
    # exclude both members rather than silently training on a one-sided pair.
    bad_pair_ids = set(pair_train.loc[pair_train.excluded_row_candidate, "pair_id"].astype(int))
    pair_train["excluded_from_experiment"] = pair_train.pair_id.isin(bad_pair_ids)
    pair_train.to_csv(OUT / "pair_train_reviewed.csv", index=False, encoding="utf-8-sig")
    pair_train = pair_train.loc[~pair_train.excluded_from_experiment].copy()
    pair_train["source"] = "manually_reviewed_synthetic_pairs"
    pair_train["split"] = "train"
    pair_train["origin"] = "synthetic_pair"
    pair_train["key_md5"] = pair_train.key.map(lambda x: hashlib.md5(x.encode("utf-8")).hexdigest())
    pair_train["challenge_max_jaccard"] = pair_train.challenge_max_jaccard.astype(float)
    pair_train["challenge_reference_id"] = pair_train.challenge_reference_id.astype(int)
    pair_train["excluded_unapproved_decision"] = False
    pair_train["excluded_unreviewed_conflict"] = False
    pair_train["excluded_challenge_near_duplicate"] = False

    clean["origin"] = "HAYAA_current_revision"
    columns = ["text", "label", "source", "split", "key", "key_md5", "origin",
               "challenge_max_jaccard", "challenge_reference_id", "excluded_unapproved_decision",
               "excluded_unreviewed_conflict", "excluded_challenge_near_duplicate"]
    hayaa = clean[columns].copy()
    pair_rows = pair_train[columns].copy()
    experiment = pd.concat([hayaa, pair_rows], ignore_index=True)
    for split in ("train", "validation", "test"):
        experiment.loc[experiment.split.eq(split)].to_parquet(OUT / f"{split}.parquet", index=False)

    # Reviewer queue: one row per conflict key, no proposed relabels.
    grouped = []
    for key, group in conflict_rows.groupby("dup_key_md5", sort=True):
        grouped.append({"dup_key_md5": key, "row_count": len(group),
                        "labels": ";".join(map(str, sorted(group.label.unique()))),
                        "sources": ";".join(sorted(set("|".join(group.source_tag.fillna("").astype(str)).split("|")))),
                        "texts_json": json.dumps(group.text.fillna("").astype(str).tolist(), ensure_ascii=False),
                        "review_status": "needs_human_adjudication", "reviewed_label": "", "reviewer_note": ""})
    pd.DataFrame(grouped).to_csv(OUT / "conflict_group_review_queue.csv", index=False, encoding="utf-8-sig")

    # Preserve all 91 old action hashes. Current text is attached only when the exact
    # stored hash matches; no proposed label is applied to the experiment.
    legacy = pd.read_csv(DATA / "hayaa_relabel_rows.csv", encoding="utf-8-sig")
    exclusions_legacy = pd.read_csv(DATA / "hayaa_exclude_rows.csv", encoding="utf-8-sig")
    legacy = legacy.rename(columns={"train_row": "historical_train_row", "action": "proposed_action"})
    exclusions_legacy = exclusions_legacy.rename(columns={"train_row": "historical_train_row", "reason": "proposed_action"})
    queue = pd.concat([legacy[["historical_train_row", "key_md5", "proposed_action", "new_label", "reason"]],
                       exclusions_legacy.assign(new_label=np.nan)[["historical_train_row", "key_md5", "proposed_action", "new_label"]]
                       .assign(reason="historical exclusion record")], ignore_index=True)
    queue = queue.merge(decision_map[["key_md5", "text", "semantic_review", "review_note"]], on="key_md5", how="left")
    queue["current_revision_match"] = queue.key_md5.isin(set(decision_map.key_md5))
    queue["approval_status"] = "unapproved; excluded from current experiment when matched"
    queue["final_label"] = ""
    queue.to_csv(OUT / "historical_decision_review_queue.csv", index=False, encoding="utf-8-sig")

    # Dataset summaries by native split and exploded source tags (counts can overlap
    # because one record can carry multiple source tags).
    counts = experiment.groupby(["split", "origin", "label"], dropna=False).size().rename("rows").reset_index()
    counts.to_csv(OUT / "split_label_counts.csv", index=False, encoding="utf-8-sig")
    src = experiment.loc[experiment.origin.eq("HAYAA_current_revision"), ["split", "label", "source"]].copy()
    src["source"] = src.source.fillna("").str.split("|")
    src = src.explode("source")
    source_counts = src.groupby(["split", "source", "label"], dropna=False).size().rename("rows").reset_index()
    source_counts.to_csv(OUT / "source_label_counts.csv", index=False, encoding="utf-8-sig")

    summary = {
        "source_repo": "youssefreda9/HAYAA", "source_revision": REVISION,
        "historical_clean_v1_recovered": False,
        "cleaned_current_rows_before_review_exclusions": int(len(train) + len(val) + len(test)),
        "conflict_groups_removed_by_m2_cleaning": int(len(conflicts)),
        "conflict_rows_removed_by_m2_cleaning": conflict_rows_removed,
        "conflict_review_groups": int(len(grouped)), "conflict_review_rows": int(len(conflict_rows)),
        "matched_unapproved_decision_hashes": int(decision_map.key_md5.nunique()),
        "stored_historical_action_hashes": int(len(queue)),
        "historical_action_hashes_not_found_in_current_revision": int((~queue.current_revision_match).sum()),
        "unapproved_decision_training_rows_excluded": int((train_mask & matched_decision).sum()),
        "unreviewed_conflict_review_groups": int(conflict_rows.dup_key_md5.nunique()),
        "unreviewed_conflict_key_strings_excluded_from_training": int(len(reviewed_conflict_keys)),
        "training_rows_matching_conflict_review_queue_excluded": int((train_mask & unreviewed_conflict_match).sum()),
        "challenge_near_rows_excluded_hayaa_all_splits": int(near_flag.sum()),
        "independent_eval_rows_used_only_for_leakage_exclusion": int(independent_eval_rows),
        "train_rows_excluded_by_challenge_near_duplicate": int((train_mask & near_flag).sum()),
        "train_rows_excluded_total": int((train_mask & (matched_decision | unreviewed_conflict_match | near_flag)).sum()),
        "pair_boundary_review_ids_excluded": sorted(boundary_ids),
        "pair_train_rows_before_filters": pair_train_rows_before_filters,
        "pair_train_rows_after_filters": int(len(pair_train)),
        "pair_ids_excluded_as_a_unit": sorted(bad_pair_ids),
        "pair_train_near_duplicates_with_hayaa_validation_test_removed": int((pair_eval_near >= 0.35).sum()),
        "train_val_test": {s: int((experiment.split == s).sum()) for s in ("train", "validation", "test")},
        "label_counts": {s: experiment.loc[experiment.split == s, "label"].value_counts().sort_index().to_dict()
                         for s in ("train", "validation", "test")},
        "threshold_or_label_changes_applied": 0,
        "challenge_inputs_used_for_fit_or_selection": 0,
        "notes": ["All historical row decisions remain unapproved; matched rows are excluded only from current training.",
                  "Conflict rows are exported for human review; no model or keyword is used to relabel them.",
                  "Synthetic pair rows are marked with origin=synthetic_pair and enter training only.",
                  "The existing challenge and development texts plus near variants are excluded from every experiment split."]
    }
    (OUT / "preparation_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
