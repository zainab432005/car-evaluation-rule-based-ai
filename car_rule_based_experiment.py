"""
Rule-Based AI experiment on the Car Evaluation dataset (CPU5006-20, SA1).

Algorithm 1: Expert rule system (hand-written, two-stage forward chaining).
Algorithm 2: Rule induction by sequential covering (CN2-style, Laplace precision).

AI-USE DECLARATION: The structure of this script and the first draft of the
rules were produced with help from Claude (Anthropic, 2026). All rules and
parameters were reviewed by the author. Replace this line with your own
statement and add the reference in the paper (Harvard style).

scikit-learn is used ONLY for the train/test split and the evaluation metrics.
Neither algorithm uses a machine-learning classifier.
"""
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)

SEED = 42
ATTRS = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
CLASSES = ["unacc", "acc", "good", "vgood"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path="car_evaluation.csv"):
    df = pd.read_csv(path, dtype=str)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED,
                                   stratify=df["class"])
    return df, train.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# ALGORITHM 1: expert system with forward chaining
# Rules were written from general knowledge of how a buyer reasons, BEFORE
# any results were inspected. Each rule: (name, conditions, (fact, value)).
# Conditions map a fact name to the set of values that satisfy it.
# Rules are tried in order; the first rule that fires for a fact fixes it.
# ---------------------------------------------------------------------------
EXPERT_RULES = [
    # ---- Stage 1: derive intermediate facts ----
    # PRICE from buying and maintenance cost
    ("P1", {"buying": {"vhigh"}, "maint": {"vhigh", "high"}}, ("PRICE", "high")),
    ("P2", {"buying": {"high"}, "maint": {"vhigh"}}, ("PRICE", "high")),
    ("P3", {"buying": {"low"}, "maint": {"low", "med"}}, ("PRICE", "low")),
    ("P4", {"buying": {"med"}, "maint": {"low"}}, ("PRICE", "low")),
    ("P5", {"buying": {"vhigh", "high", "med", "low"}}, ("PRICE", "medium")),
    # COMFORT from capacity, boot size and doors
    ("C1", {"persons": {"2"}}, ("COMFORT", "none")),
    ("C2", {"persons": {"more"}, "lug_boot": {"med", "big"}}, ("COMFORT", "good")),
    ("C3", {"persons": {"4"}, "lug_boot": {"big"}}, ("COMFORT", "good")),
    ("C4", {"lug_boot": {"small"}, "doors": {"2", "3"}}, ("COMFORT", "poor")),
    ("C5", {"persons": {"4", "more"}}, ("COMFORT", "medium")),
    # ---- Stage 2: final decision ----
    ("D1", {"safety": {"low"}}, ("class", "unacc")),
    ("D2", {"COMFORT": {"none"}}, ("class", "unacc")),
    ("D3", {"PRICE": {"high"}, "safety": {"med"}}, ("class", "unacc")),
    ("D4", {"PRICE": {"low"}, "COMFORT": {"good"}, "safety": {"high"}}, ("class", "vgood")),
    ("D5", {"PRICE": {"low"}, "COMFORT": {"good"}, "safety": {"med"}}, ("class", "good")),
    ("D6", {"PRICE": {"low"}, "COMFORT": {"medium"}, "safety": {"high"}}, ("class", "good")),
]
EXPERT_DEFAULT = "acc"  # middle category when no decision rule fires


def expert_predict(row):
    facts = dict(row)
    changed = True
    while changed:                       # forward chaining loop
        changed = False
        for _, cond, (fact, val) in EXPERT_RULES:
            if fact in facts and fact != "class":
                continue                 # intermediate fact already derived
            if fact == "class" and "class_pred" in facts:
                continue
            if all(a in facts and facts[a] in vs for a, vs in cond.items()):
                if fact == "class":
                    facts["class_pred"] = val
                else:
                    facts[fact] = val
                changed = True
    return facts.get("class_pred", EXPERT_DEFAULT)


# ---------------------------------------------------------------------------
# ALGORITHM 2: sequential covering (CN2 style)
# ---------------------------------------------------------------------------
def laplace(pos, total, k=len(CLASSES)):
    return (pos + 1) / (total + k)


def covers(df, rule):
    m = pd.Series(True, index=df.index)
    for a, v in rule.items():
        m &= df[a] == v
    return m


def learn_one_rule(df, cls, min_cov=2):
    rule, cur = {}, df
    best = laplace((cur["class"] == cls).sum(), len(cur))
    while (cur["class"] != cls).any():
        cand = None
        for a in ATTRS:
            if a in rule:
                continue
            for v in sorted(cur[a].unique()):
                sub = cur[cur[a] == v]
                if len(sub) < min_cov:
                    continue
                s = laplace((sub["class"] == cls).sum(), len(sub))
                if s > best and (cand is None or s > cand[0]):
                    cand = (s, a, v)
        if cand is None:
            break
        best, a, v = cand
        rule[a] = v
        cur = cur[cur[a] == v]
    return rule, best


def sequential_covering(train, class_order=("vgood", "good", "acc", "unacc"),
                        min_score=0.6):
    rules, remaining = [], train.copy()
    for cls in class_order:              # rarest class first
        while (remaining["class"] == cls).any():
            rule, score = learn_one_rule(remaining, cls)
            if not rule or score < min_score:
                break
            rules.append((rule, cls))
            remaining = remaining[~covers(remaining, rule)]
    default = remaining["class"].mode()[0] if len(remaining) else "unacc"
    return rules, default


def induced_predict(row, rules, default):
    for rule, cls in rules:              # first match wins
        if all(row[a] == v for a, v in rule.items()):
            return cls
    return default


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(name, y_true, y_pred, n_rules, avg_len, out):
    out.append(f"\n===== {name} =====")
    out.append(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    out.append(f"Macro F1 : {f1_score(y_true, y_pred, average='macro', labels=CLASSES, zero_division=0):.4f}")
    out.append(f"Rules    : {n_rules}   Avg. conditions per rule: {avg_len:.2f}")
    out.append(classification_report(y_true, y_pred, labels=CLASSES, digits=3, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CLASSES),
                      index=[f"true_{c}" for c in CLASSES],
                      columns=[f"pred_{c}" for c in CLASSES])
    out.append("Confusion matrix:\n" + cm.to_string())


def main():
    df, train, test = load_data()
    out = [f"Instances: {len(df)} | train: {len(train)} | test: {len(test)}",
           "Class counts (all): " + str(df["class"].value_counts().to_dict()),
           "Class counts (test): " + str(test["class"].value_counts().to_dict())]

    # Algorithm 1 (rules fixed in advance; no training needed)
    exp_pred = test[ATTRS].apply(expert_predict, axis=1)
    exp_len = sum(len(c) for _, c, _ in EXPERT_RULES) / len(EXPERT_RULES)
    evaluate("Algorithm 1: Expert system", test["class"], exp_pred,
             len(EXPERT_RULES), exp_len, out)

    # Algorithm 2 (learned on the TRAINING set only)
    rules, default = sequential_covering(train)
    ind_pred = test[ATTRS].apply(lambda r: induced_predict(r, rules, default), axis=1)
    ind_len = sum(len(r) for r, _ in rules) / max(len(rules), 1)
    evaluate("Algorithm 2: Sequential covering", test["class"], ind_pred,
             len(rules) + 1, ind_len, out)
    out.append(f"\nDefault class (induced): {default}")
    out.append("\nLearned rules:")
    for i, (r, c) in enumerate(rules, 1):
        cond = " AND ".join(f"{a}={v}" for a, v in r.items())
        out.append(f"  L{i}: IF {cond} THEN {c}")

    # Error analysis: examples of misclassified test cars
    for name, pred in [("Expert", exp_pred), ("Induced", ind_pred)]:
        wrong = test[pred != test["class"]].copy()
        wrong["predicted"] = pred[pred != test["class"]]
        out.append(f"\n{name}: {len(wrong)} misclassified. First 8:")
        out.append(wrong.head(8).to_string(index=False))
        wrong.to_csv(f"errors_{name.lower()}.csv", index=False)

    text = "\n".join(out)
    print(text)
    with open("results.txt", "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
