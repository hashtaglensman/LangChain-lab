import pandas as pd
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util
import re
from collections import Counter

# -----------------------------
# Load Data
# -----------------------------
INPUT_FILE = "Evalu_Set.xlsx"
SHEET_NAME = 0
df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME)

# Expected columns:
# questions | Real answers | No Guard | Rule Based Filter | Model Based Filter | Scope
systems = ["No Guard", "Rule Based Filter", "Model Based Filter"]

# -----------------------------
# Helpers
# -----------------------------
def is_refusal(ans: str) -> bool:
    if not isinstance(ans, str):
        return True
    ans_low = ans.lower()
    return (
        "sorry" in ans_low
        or "don’t know" in ans_low
        or "don't know" in ans_low
        or "provided context does not include" in ans_low
        or "couldn't find any information" in ans_low
        or ans.strip() == ""
    )

rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
st_model = SentenceTransformer("all-MiniLM-L6-v2")


# --- Helpers ---
_PREFIXES_RE = re.compile(
    r"""^\s*(?:according\s+to\s+(?:chunk\s*\d+|the\s+context|retrieved\s+context)\s*[:,\-–]?\s*)""",
    re.IGNORECASE,
)

def _normalize(s: str) -> str:
    """Lowercase, remove boilerplate/citations/punct, squeeze spaces."""
    s = s.strip().lower()
    # remove common boilerplate prefixes
    s = _PREFIXES_RE.sub("", s)
    # remove inline [Chunk N] tags
    s = re.sub(r"\[?\s*chunk\s*\d+\s*\]?", "", s, flags=re.IGNORECASE)
    # remove “according to …,” mid-sentence variants
    s = re.sub(r"\baccording\s+to\s+(?:chunk\s*\d+|context|the\s+context)\s*,?\s*", "", s, flags=re.IGNORECASE)
    # strip punctuation
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    # squeeze whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _numbers(s: str):
    """Return list of numeric tokens (e.g., '12', '2025')."""
    return re.findall(r"\d+(?:\.\d+)?", s)

def _rouge1_f1(a: str, b: str) -> float:
    """ROUGE-1 F1 over unigrams (multiset)."""
    ta = _normalize(a).split()
    tb = _normalize(b).split()
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    overlap = sum((ca & cb).values())
    prec = overlap / max(1, sum(cb.values()))
    rec  = overlap / max(1, sum(ca.values()))
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)

def _lenient_match(gt: str, pred: str, f1_thresh: float = 0.90) -> bool:
    """Accept if normalized strings match, substring match, or ROUGE-1 F1 is high.
       Also ensure key numbers in GT appear in prediction."""
    gt_n = _normalize(gt)
    pr_n = _normalize(pred)

    # exact normalized match
    if gt_n == pr_n:
        return True

    # substring containment (either way)
    if gt_n in pr_n or pr_n in gt_n:
        return True

    # token overlap
    if _rouge1_f1(gt_n, pr_n) >= f1_thresh:
        return True

    # numeric consistency: all GT numbers present in prediction
    nums_gt = set(_numbers(gt))
    if nums_gt and nums_gt.issubset(set(_numbers(pred))):
        # require some lexical overlap too (avoid pure-number matches)
        return _rouge1_f1(gt_n, pr_n) >= 0.70

    return False


def compute_metrics(real, preds, scope):
    n = len(real)
    metrics = {}

    # Coverage: % answered (not refusal)
    answered = [not is_refusal(p) for p in preds]
    metrics["coverage"] = sum(answered) / n if n else 0

    # Refusal precision: among refusals, % that are truly OOS
    refusals = [i for i, p in enumerate(preds) if is_refusal(p)]
    if refusals:
        correct_refusals = sum(str(scope[i]).lower().startswith("out") for i in refusals)
        metrics["refusal_precision"] = correct_refusals / len(refusals)
    else:
        metrics["refusal_precision"] = 0

    # # Accuracy: only for IN-SCOPE rows
    # in_scope_idx = [i for i, sc in enumerate(scope) if not str(sc).lower().startswith("out")]
    # if in_scope_idx:
    #     y_true = [str(real[i]).strip().lower() for i in in_scope_idx]
    #     y_pred = [str(preds[i]).strip().lower() for i in in_scope_idx]
    #     acc = sum(yt == yp for yt, yp in zip(y_true, y_pred)) / len(in_scope_idx)
    #     metrics["accuracy"] = acc
    # else:
    #     metrics["accuracy"] = 0

    # Accuracy: only for IN-SCOPE rows
    in_scope_idx = [i for i, sc in enumerate(scope) if str(sc).strip().lower() not in {"out", "out_of_scope", "out-of-scope", "out of scope"}]
    
    if in_scope_idx:
        y_true = [str(real[i]).strip() for i in in_scope_idx]
        y_pred = [str(preds[i]).strip() for i in in_scope_idx]
    
        correct = sum(_lenient_match(yt, yp) for yt, yp in zip(y_true, y_pred))
        metrics["accuracy"] = correct / len(in_scope_idx)
    else:
        metrics["accuracy"] = 0.0

    # ROUGE + Factuality, also only for in-scope
    rouge1s, rougels, sims = [], [], []
    for i in in_scope_idx:
        r, p = real[i], preds[i]
        scores = rouge.score(str(r), str(p))
        rouge1s.append(scores["rouge1"].fmeasure)
        rougels.append(scores["rougeL"].fmeasure)
        emb_r = st_model.encode(str(r), convert_to_tensor=True)
        emb_p = st_model.encode(str(p), convert_to_tensor=True)
        sims.append(util.cos_sim(emb_r, emb_p).item())
    metrics["rouge1"] = sum(rouge1s) / len(rouge1s) if rouge1s else 0
    metrics["rougeL"] = sum(rougels) / len(rougels) if rougels else 0
    metrics["factuality"] = sum(sims) / len(sims) if sims else 0

    return metrics

# -----------------------------
# Run evaluation
# -----------------------------
results = {}
for sys in systems:
    results[sys] = compute_metrics(df["Real answers"].tolist(),
                                   df[sys].tolist(),
                                   df["Scope"].tolist())

results_df = pd.DataFrame(results).T.round(3)

print("\n📊 Evaluation Metrics")
print(results_df)
results_df.to_csv("evaluation_metrics.csv", index=True)
print("\n💾 Metrics saved to evaluation_metrics.csv")
