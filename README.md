<div align="center">

# ◉ Pulse AI v2

### Explainable Sentiment Analysis · Evidence Spans · Aspect Scores · Calibrated Uncertainty

![Python](assets/badges/python.svg)
![Streamlit](assets/badges/streamlit.svg)
![Benchmark](assets/badges/benchmark.svg)
![Tests](assets/badges/tests.svg)
![Licence](assets/badges/licence.svg)

## Can a sentiment score show its evidence?

A transparent engine reads negation, contrast and emphasis —<br>
then shows the exact words behind every verdict.

[**Benchmark**](#benchmark--measured-with-the-weak-spot-showing) · [**Architecture**](#architecture) · [**Batch analysis**](#batch-analysis) · [**Security posture**](#security-posture) · [**Scope**](#scope)

| Accuracy (synthetic) | Macro F1 | Examples | Median latency |
|:---:|:---:|:---:|:---:|
| **96.8%** | **0.960** | **220** | **0.17 ms / text** |

<sub>Benchmark figures are measured on synthetic, template-generated data whose labels are known by construction.<br>
They test the engine's mechanics — with its weakest category reported in plain sight below.<br>
Latency is machine-dependent; every other figure is deterministic and reproducible.</sub>

</div>

## The idea

Most sentiment tools hand you a label and a percentage — then ask you to trust them.

Pulse AI takes the opposite position: **a score you cannot interrogate is a score you cannot use.**

Every verdict comes with its evidence: the words that moved it, the modifiers applied to each one, the aspects it touched, and an uncertainty estimate that falls when the text argues with itself.

> *"The design is beautiful and the team was genuinely helpful, but delivery was painfully slow and the price feels hard to justify. Support, to their credit, replied quickly and fixed it."*
>
> **Verdict: Positive (+0.36, confidence 72%)** — and here is the whole argument:

| Word | Contribution | How it was read |
|---|---:|---|
| slow | −4.10 | intensifier *painfully* ×1.35, clause after *but* ×1.6 |
| hard | −1.92 | clause after *but* ×1.6 |
| fixed | +1.90 | as written |
| helpful | +1.86 | intensifier *genuinely* ×1.3, clause before *but* ×0.55 |
| beautiful | +1.71 | clause before *but* ×0.55 |
| quickly | +1.70 | as written |

The sentence trajectory tells the story the single label hides: sentence one scores **−0.63**, sentence two **+0.77**.

The aspect view separates what a brand team actually acts on: **service +0.67, design +0.43, support +0.31** against **speed −0.45** and **price −0.84**.

## How it reads

The engine is a curated lexicon with structure rules — small enough to audit line by line, deliberate enough to handle the constructions that break naive word-counting:

- **Negation scope** — *not bad* reads positive, but milder than *good*; negation stops at punctuation and reaches only three content words.
- **Intensifiers & diminishers** — *absolutely excellent* and *slightly disappointing* are not the same signal at different volumes; they are scaled, and the scaling is shown.
- **Contrast clauses** — in *great food, but the service was slow*, the clause after *but* carries the verdict (×1.6) and what came before is discounted (×0.55). Concessive openers (*although…*) are discounted until the comma.
- **Phrases before words** — *never again*, *waste of money*, *no complaints*, *exceeded expectations* are read as units.
- **Morphology** — the *un-* prefix flips known stems (*unpleasant*, *unhelpful*) without needing every form memorised.
- **Emphasis** — capitalisation and exclamation marks strengthen, modestly and visibly.
- **Aspects** — sentiment is attributed to what it is about (service, support, price, quality, speed, design, reliability, cleanliness, location, communication) by proximity within the same sentence.
- **Emotion cues** — joy, anger, sadness, fear, trust and surprise shares, labelled heuristic everywhere they appear.
- **Uncertainty** — mixed signals, single-word evidence, possible sarcasm and factual text with no sentiment words are flagged, and confidence drops accordingly. A neutral verdict on no evidence is reported at 52% confidence, not dressed up as certainty.

## The mathematics

Each evidence word $i$ contributes its lexicon valence $v_i$, scaled by its modifiers $m_i$ (intensifier, diminisher, capitalisation, exclamation) and its clause weight $w_i$, with negation flipping the sign at reduced strength:

$$
c_i = \pm\, v_i \cdot m_i \cdot w_i
\qquad
r = \sum_i c_i
\qquad
\text{compound} = \frac{r}{\sqrt{r^2 + 9}} \in (-1,\,1)
$$

The compound is labelled **positive** at $\geq +0.08$, **negative** at $\leq -0.08$, and **neutral** between.

Confidence combines compound strength, agreement between positive and negative mass, and evidence count, bounded to $[0.50, 0.97]$.

The engine is never certain — and says so.

## Architecture

```mermaid
flowchart TD
    A["Text or CSV upload"] --> B["Security guards<br/>size, rows, columns, encoding"]
    B --> C["Phrase matching"]
    C --> D["Token scoring<br/>negation, modifiers, clause weights"]
    D --> E["Compound score<br/>and calibrated confidence"]
    E --> F["Evidence spans<br/>drivers, trajectory, aspects"]
    F --> G["Dashboard<br/>single and batch views"]
    F --> H["Batch summary<br/>distribution, aspects, drift"]
    H --> I["CSV export<br/>formula-injection safe"]
```

```
pulse-ai/
├── app.py                  # Streamlit dashboard (single · batch · methodology)
├── inference.py            # back-compatible SentimentEngine entry point
├── pulse/
│   ├── lexicon.py          # every valence, aspect and cue — auditable
│   ├── engine.py           # negation, contrast, trajectory, aspects, confidence
│   ├── batch.py            # distribution, aspect roll-up, drift-ready summary
│   ├── security.py         # upload limits, CSV parsing, safe export
│   └── sample_data.py      # synthetic demo feedback
├── benchmark/              # dataset, per-example results, summary metrics
├── scripts/run_benchmark.py
├── tests/                  # 65 tests: mechanics, batch, security guards
└── assets/                 # figures generated from benchmark results
```

## Benchmark — measured, with the weak spot showing

The benchmark is **synthetic by design**: 220 template-generated examples, across ten categories, whose labels are known by construction.

It verifies that the mechanics work — negation, contrast, intensification, neutral factual text.

It also deliberately includes idioms (*"the room was a shoebox"*, *"checkout was a breeze"*), where a lexicon engine is expected to struggle. It does, at 30% — and that number is in the chart, not in a footnote.

<br>

### Figure 1 — Where the engine succeeds, and where it struggles

Each bar is accuracy within one construction category. Read it as a map of the mechanics, not as a single headline score.

<div align="center">

<img src="assets/benchmark-categories.png" width="560" alt="Accuracy by construction category: 100% on nine mechanics categories, 30% on idioms">

<br>

<sub><b>What to see:</b> nine mechanics categories at 100%; idioms at 30%.<br>
The weak spot is visible, measured, and deliberately not averaged away.</sub>

</div>

<br>

### Figure 2 — What kinds of mistakes it makes

Rows are the true label; columns are the predicted label. The diagonal is correct. Everything off the diagonal is an error — and its direction matters.

<div align="center">

<img src="assets/benchmark-confusion.png" width="560" alt="Confusion matrix over 220 synthetic examples">

<br>

<sub><b>What to see:</b> every error is polarity read as neutral.<br>
Positive is never read as negative, or the reverse.</sub>

</div>

<br>

Every error is a polarity text read as neutral — never positive read as negative or the reverse.

That is the failure mode the design prefers. When evidence is idiomatic and invisible to the lexicon, the engine abstains toward neutral with low confidence instead of guessing a direction.

<br>

### Figure 3 — Whether its confidence can be trusted

Each point compares stated confidence with observed accuracy in that confidence bin. Points above the diagonal mean the engine was more accurate than it claimed.

<div align="center">

<img src="assets/benchmark-calibration.png" width="560" alt="Confidence calibration: stated confidence against observed accuracy">

<br>

<sub><b>What to see:</b> observed accuracy sits above stated confidence in every bin.<br>
The engine under-claims rather than over-claims.</sub>

</div>

<br>

### Figure 4 — How cleanly the three verdicts separate

Each curve shows compound scores for one true label. Separation means the score carries the verdict; overlap near zero is where uncertainty should rise.

<div align="center">

<img src="assets/benchmark-distribution.png" width="560" alt="Compound score distribution by true label">

<br>

<sub><b>What to see:</b> positive and negative texts separate clearly,<br>
while neutral text gathers around zero — as it should.</sub>

</div>

<br>

Confidence is conservative on this benchmark. Under-confidence is the honest direction for a tool whose scores people may act on.

<br>

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Positive | 1.000 | 0.968 | 0.984 | 95 |
| Neutral | 0.851 | 1.000 | 0.920 | 40 |
| Negative | 1.000 | 0.953 | 0.976 | 85 |

<br>

Reproduce everything — dataset, results and figures — with one command:

```bash
python scripts/run_benchmark.py
```

## Batch analysis

Upload a CSV of feedback and the dashboard returns the verdict distribution, compound-score histogram, mean sentiment per aspect, and the words that moved the batch most.

It also reports low-confidence and mixed-signal shares, plus a first-half vs second-half drift view for chronologically ordered data.

The export carries label, compound, confidence and flags per row — with every cell neutralised against spreadsheet formula injection.

```python
from pulse import SentimentEngine, analyse_batch

engine = SentimentEngine()
result = engine.analyze("Great food, but the service was painfully slow.")
print(result.label, round(result.compound, 2))        # NEGATIVE -0.63
print([(d.text, round(d.contribution, 2)) for d in result.drivers])

results, summary = analyse_batch(engine, ["Excellent service.", "Terrible."])
print(summary["label_shares"], summary["mean_compound"])
```

The v1 API is preserved: `SentimentEngine().predict(text)` still returns `label` and `confidence` — now with the full evidence attached.

## Security posture

The app accepts text and files from whoever is looking at it, and hands a CSV back.

The guards match that threat model:

| Surface | Guard |
|---|---|
| Upload size | 5 MB ceiling, enforced in the app and in Streamlit config |
| Batch volume | 5,000 rows, 50 columns, 5,000 characters per cell — caps reported, never silent |
| Single text | 10,000-character ceiling, truncation flagged in the result |
| CSV parsing | UTF-8/BOM with Latin-1 fallback, duplicate headers made unique, no formula evaluation |
| CSV export | Formula-injection neutralisation on every cell and header (`=`, `+`, `-`, `@`, tab, CR, `\|`, `%`) |
| Deserialization | None — no pickle, no eval, no exec anywhere; a test enforces this |
| Determinism | Same text, same result, on any machine — no randomness in scoring |

## What changed in v2

v1 loaded a DistilBERT pipeline through PyTorch and returned a label and a score.

v2 replaces it with the transparent local engine above. The dependency tree shrinks to Streamlit, pandas and Plotly (pinned), cold starts are instant, and every number can be explained to the person who has to act on it.

The trade is stated plainly in the benchmark: idioms and deep sarcasm belong to large models; auditability and determinism belong here.

## Scope

English, customer-feedback-style text is the home ground — reviews, support messages, survey comments, product feedback.

Within that ground, the engine is at its best exactly where word-counting fails: negation, contrast, mixed verdicts and aspect-level reading.

Outside it, uncertainty flags and conservative confidence are the product working as designed. The engine would rather tell you it is unsure than be confidently wrong in a direction.

<br>

<div align="center">

**Ahmed Zarai** · MIT licence, see `LICENSE.txt`

<sub>the art of looking twice</sub>

</div>
