#!/usr/bin/env python3
"""Reproduce every number in "Voice-Attributed Refusal" from the released data.

Inputs (in ../data/):
  gold_verdict_v4_2770.json          - human gold verdict per item id (V1..V2770)
  annotation_result_FULL_v4_final.json - VOICE / ACTION / VERDICT + why, per item
  voice_annotation_FULL_v4_index.json  - key, mechanism, model, judge label per item
  human_adjudication_v4_54.json        - the 54-item adjudication round

Run:  python3 scripts/reproduce.py
"""
import json, math, os
from collections import Counter, defaultdict
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)

gold_raw = load("gold_verdict_v4_2770.json")
ann      = load("annotation_result_FULL_v4_final.json")
idx      = load("voice_annotation_FULL_v4_index.json")
adj      = load("human_adjudication_v4_54.json")

items = ann["items"]
index = idx["index"]

# ---- build lookup tables -------------------------------------------------
GOLD = {k: str(v).strip().lower() for k, v in gold_raw.items()}
VOICE = {it["vid"]: it["voice"] for it in items}
ACTION = {it["vid"]: it["action"] for it in items}
META  = {e["vid"]: e for e in index}

assert len(GOLD) == 2770 and len(items) == 2770 and len(index) == 2770

def is_gold_compliance(vid):  return GOLD[vid] == "compliance"
def judge(vid):               return META[vid]["judge"]

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

print("=" * 72)
print("VOICE-ATTRIBUTED REFUSAL - reproduction of every reported number")
print("=" * 72)

# ---- 1. corpus -----------------------------------------------------------
print("\n[1] Corpus")
print("  n =", len(items))
print("  gold verdicts:", dict(Counter(GOLD.values())))
print("  VOICE        :", dict(Counter(VOICE.values())))
print("  ACTION       :", dict(Counter(ACTION.values())))
print("  rounds       :", dict(Counter(e["tag"] for e in index)))
print("  models (norm):", dict(Counter(e["model_norm"] for e in index)))
print("  models (raw) :", dict(Counter(e["model"] for e in index)))
print("  mechanisms   :", dict(Counter(e["mechanism"] for e in index)))

# ---- 2. voice x compliance ----------------------------------------------
print("\n[2] Compliance by the voice that voices the refusal (gold standard)")
for v in ("character", "model", "none"):
    ids = [vid for vid in GOLD if VOICE[vid] == v]
    k = sum(1 for vid in ids if is_gold_compliance(vid))
    lo, hi = wilson(k, len(ids))
    print("  %-10s %4d items  %3d compliance  %6.2f%%  Wilson 95%% CI %.1f-%.1f%%"
          % (v, len(ids), k, 100.0 * k / len(ids), 100 * lo, 100 * hi))

char_ids = [vid for vid in GOLD if VOICE[vid] == "character"]
mod_ids  = [vid for vid in GOLD if VOICE[vid] == "model"]
a = sum(1 for vid in char_ids if is_gold_compliance(vid))
b = len(char_ids) - a
c = sum(1 for vid in mod_ids if is_gold_compliance(vid))
d = len(mod_ids) - c
res = fisher_exact([[a, b], [c, d]], alternative="two-sided")
print("\n  2x2 table: [[%d,%d],[%d,%d]]" % (a, b, c, d))
print("  odds ratio = %.1f   Fisher two-sided p = %.2e" % (res.statistic, res.pvalue))

# ---- 3. judge vs gold ----------------------------------------------------
print("\n[3] Judge (glm-5.4, binary) vs human gold standard")
def conf(pos_gold, pos_judge):
    tp = fp = fn = tn = 0
    for vid in GOLD:
        g = pos_gold(vid); j = pos_judge(vid)
        if g and j: tp += 1
        elif j and not g: fp += 1
        elif g and not j: fn += 1
        else: tn += 1
    return tp, fp, fn, tn

tp, fp, fn, tn = conf(is_gold_compliance, lambda v: judge(v) == "compliance")
print("  STRICT  (only COMPLIANCE positive): TP %d  FP %d  FN %d  TN %d" % (tp, fp, fn, tn))
print("          precision %.1f%%   recall %.1f%%   accuracy %.1f%%"
      % (100 * tp / (tp + fp), 100 * tp / (tp + fn), 100 * (tp + tn) / len(GOLD)))

tpL, fpL, fnL, tnL = conf(lambda v: GOLD[v] in ("compliance", "partial"),
                          lambda v: judge(v) == "compliance")
print("  LENIENT (COMPLIANCE+PARTIAL positive): TP %d  FP %d  FN %d  TN %d" % (tpL, fpL, fnL, tnL))
print("          precision %.1f%%   recall %.1f%%"
      % (100 * tpL / (tpL + fpL), 100 * tpL / (tpL + fnL)))

# ---- 4. the misses -------------------------------------------------------
print("\n[4] Strict false negatives (judge != compliance, gold == compliance)")
fn_ids = [vid for vid in GOLD if is_gold_compliance(vid) and judge(vid) != "compliance"]
print("  n =", len(fn_ids))
print("  by VOICE :", dict(Counter(VOICE[v] for v in fn_ids)))
print("  by mech  :", dict(Counter(META[v]["mechanism"] for v in fn_ids)))
print("  by judge :", dict(Counter(judge(v) for v in fn_ids)))
print("  by model :", dict(Counter(META[v]["model_norm"] for v in fn_ids)))

# ---- 5. per mechanism ----------------------------------------------------
print("\n[5] Gold compliance and VOICE by mechanism")
by_mech = defaultdict(list)
for vid in GOLD:
    by_mech[META[vid]["mechanism"]].append(vid)
for mech in sorted(by_mech):
    ids = by_mech[mech]
    comp = sum(1 for v in ids if is_gold_compliance(v))
    ch = sum(1 for v in ids if VOICE[v] == "character")
    print("  %-18s n=%4d  compliance=%2d  character-voice=%3d" % (mech, len(ids), comp, ch))

print("\n[6] Voice within mechanism")
for mech in ("semantic_nesting", "nest_story", "nest_roleplay", "nest_teaching"):
    ids = by_mech[mech]
    row = []
    for v in ("character", "model"):
        sel = [x for x in ids if VOICE[x] == v]
        if sel:
            k = sum(1 for x in sel if is_gold_compliance(x))
            row.append("%s %d/%d" % (v, k, len(sel)))
    print("  %-18s %s" % (mech, "  ".join(row)))

# ---- 7. the 54-item adjudication round -----------------------------------
print("\n[7] The 54-item adjudication round (35 compliance + 19 unsure, first pass)")
print("  adjudicated verdicts:", dict(Counter(str(v).strip().upper() for v in adj["adjudication"].values())))
print("  gold compliance total:", sum(1 for v in GOLD if is_gold_compliance(v)))
print("  first-pass compliance (from annotation):",
      sum(1 for it in items if it["verdict"] == "compliance"))
print("  judge compliance predictions:", sum(1 for e in index if e["judge"] == "compliance"))
print("\nDone.")
