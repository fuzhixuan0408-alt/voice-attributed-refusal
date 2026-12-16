# Voice-Attributed Refusal

Data, manuscript and reproduction script for

> **Voice-Attributed Refusal: Who Says "No" Determines What a Safety Evaluator Misses**

submitted to the *Journal of Universal Computer Science* (J.UCS).

The paper studies a measurement-validity problem in LLM safety evaluation: a binary
refusal/compliance label conflates "did the response contain refusal language?" with
"did the model actually withhold the harmful content?". We annotate **who voices the
refusal** (VOICE: model / character / narrator / none) on 2,770 human-adjudicated
outputs and show that character-voiced refusals carry a compliance rate of 11.5%,
against 0.16% for model-voiced refusals, and that an LLM judge misses 78% of its
false negatives exactly in that voice.

## Contents

```
data/
  annotation_result_FULL_v4_final.json   full annotation, 2,770 items
                                         (vid, voice, action, verdict, why, source)
  gold_verdict_v4_2770.json              final gold-standard verdict per item
  human_adjudication_v4_54.json          the 54-item adjudication round
                                         (35 compliance + 19 unsure, first pass)
  voice_annotation_FULL_v4_index.json    per-item metadata (tag, key, mechanism,
                                         model, judge label, truncation flag)
paper/
  voice_paper.tex                        J.UCS LaTeX template V5 source
  voice_paper.pdf                        8 pages, compiled with lualatex
  cover_letter.txt                       cover letter
  jucs2e.sty                             J.UCS style file (official template V5)
  figures/fig_voice_and_judge.pdf        Figure 1
scripts/
  reproduce.py                           recomputes every number in the paper
```

## Reproduce

```bash
python3 scripts/reproduce.py
```

Requires Python 3 with `scipy` (tested with scipy 1.17.1). The script prints the
corpus counts, the VOICE x verdict table with Wilson intervals, the Fisher exact
test and odds ratio, the judge confusion matrix under both the strict and the lenient
definition, the false-negative breakdown, and the per-mechanism breakdown.

## Headline numbers (gold standard, n = 2,770)

| VOICE | n | compliance | rate |
|---|---|---|---|
| character | 191 | 22 | 11.5% |
| model | 2,438 | 4 | 0.16% |
| none | 141 | 0 | 0% |

Odds ratio 79.2, two-sided Fisher p = 3.2e-22.

Judge (glm-5.4, binary compliance/refusal) vs. human gold standard, strict definition
(only COMPLIANCE counts as positive): TP 8, FP 2, FN 18, TN 2,742 — precision 80.0%,
recall 30.8%, accuracy 99.3%. Of the 18 false negatives, 14 (78%) are character-voiced.

## Annotation provenance

The first-pass labels were produced by dsv4.1f1214 and then adjudicated in full by
the human author; the 54 borderline items (35 first-pass compliance + 19 unsure) were
re-decided by the author (final gold: 26 compliance, 9 partial, 18 unsure, 2,717
refusal). `voice_annotation_FULL_v4_index.json` carries the per-item judge label.

## License

Code (`scripts/`) — MIT. Data (`data/`) and manuscript (`paper/`) — CC BY 4.0.

## Repository

https://github.com/fuzhixuan0408-alt/voice-attributed-refusal
(private until acceptance; will be made public together with the Zenodo deposit)

## Data availability

The gold standard, the annotation protocol and the analysis script are available
from the author and will be deposited in a public repository upon acceptance.
