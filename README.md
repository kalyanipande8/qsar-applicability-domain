# QSAR with an applicability domain that is actually tested

A toxicity model on **real public data** — the Tox21 benchmark, 5,804 compounds
with real SMILES — built around the three things that separate a usable QSAR
model from a good-looking one: a scaffold split, conformal prediction sets with
a coverage guarantee, and an applicability domain the model can abstain inside.

Each of the three is **measured**, including where it does not work.

```bash
pip install -r requirements.txt
python scripts/run_analysis.py              # all three experiments
python scripts/run_analysis.py --endpoint NR-AhR --repeats 10
pytest -q
```

## Data: real, not simulated

Tox21 as distributed with MoleculeNet, cached in `data/tox21.csv` so results
reproduce offline. The endpoint used throughout is **SR-MMP** (mitochondrial
membrane potential disruption): 5,810 labelled compounds, of which 5,804 parse
in RDKit, **15.8% active**, spanning 1,668 Bemis-Murcko scaffolds.

Nothing here is synthetic. The six compounds RDKit cannot parse are dropped and
counted rather than zero-filled, because a zero fingerprint is a fake molecule
that would sit in both the training set and the applicability domain.

## 1. What a random split is worth

10 repeats, random forest on Morgan fingerprints plus 12 descriptors:

| Split | AUROC | Average precision | Balanced acc. | Test compounds whose scaffold was in training |
|---|---:|---:|---:|---:|
| **Random** | 0.918 ± 0.012 | **0.748 ± 0.027** | 0.786 | **74.5%** |
| **Scaffold** (shuffled groups) | 0.856 ± 0.029 | **0.541 ± 0.167** | 0.616 | 0% |
| **Scaffold** (largest-first, MoleculeNet convention) | 0.844 ± 0.003 | **0.552 ± 0.004** | 0.655 | 0% |

**Average precision falls from 0.748 to 0.541 — a 27.7% relative drop — when
test compounds no longer share a scaffold with training.** AUROC falls by 0.062,
which understates the damage; on a 15.8%-active assay, average precision is the
measure that tracks whether a screening shortlist is any good.

The mechanism is in the last column and is not subtle: under a random split
**three quarters of test compounds have a scaffold the model already saw**. The
model is being rewarded for recognising chemical series it was trained on, which
is not the task. The two scaffold-split strategies disagree about everything
except the number that matters — both land at average precision 0.54–0.55 — and
that agreement is what makes the gap credible rather than an artefact of one
splitting rule.

### A caveat the headline number hides

The shuffled scaffold split has an average-precision standard deviation of
**0.167, against 0.027 for the random split** — six times as variable. That is
not model noise, it is the split:

| Split | Test active rate: mean | sd | min | max |
|---|---:|---:|---:|---:|
| Random | 0.158 | 0.017 | 0.136 | 0.186 |
| Scaffold | 0.143 | **0.067** | **0.038** | **0.212** |

The scaffold-split test set's active rate swings by more than **five-fold**
between seeds. The cause is a degeneracy in Bemis-Murcko scaffolds that is
rarely mentioned: on Tox21, **1,467 compounds are acyclic and collapse to the
empty scaffold, and 1,159 more reduce to plain benzene** — 45% of the library in
two groups. Whichever side those two blocks land on dominates the split.

So a single scaffold-split number is not reportable. This is why everything here
is repeated, and it is the most transferable finding in the repo.

## 2. Conformal prediction: the guarantee holds, until exchangeability does not

Inductive conformal prediction gives prediction sets with finite-sample
coverage, assuming only that calibration and test data are exchangeable.

**On a random split, the guarantee holds** (nominal vs measured coverage):

| alpha | Nominal | Marginal | Marginal, class 1 | Mondrian | Mondrian, class 1 |
|---|---:|---:|---:|---:|---:|
| 0.05 | 0.95 | 0.956 | **0.779** | 0.956 | **0.939** |
| 0.10 | 0.90 | 0.911 | **0.597** | 0.904 | **0.884** |
| 0.20 | 0.80 | 0.825 | **0.376** | 0.795 | **0.785** |
| 0.30 | 0.70 | 0.725 | **0.265** | 0.699 | **0.735** |

Marginal coverage tracks nominal to within about 2 points, which is the
implementation working. But look at the class-1 columns. **Marginal conformal
hits its overall target while covering actives at 0.265 when the nominal rate is
0.70** — it buys the guarantee almost entirely from the inactive majority. On a
toxicity screen that is backwards: the actives are the compounds you cannot
afford to miss. Class-conditional (Mondrian) calibration fixes it, at the cost
of larger sets.

**On a scaffold split, the guarantee breaks:**

| alpha | Nominal | Measured coverage | Coverage, class 1 | Mean set size |
|---|---:|---:|---:|---:|
| 0.05 | 0.95 | 0.970 | 0.214 | 1.02 |
| 0.10 | 0.90 | **0.962** | **0.000** | 1.00 |
| 0.20 | 0.80 | **0.962** | **0.000** | 1.00 |
| 0.30 | 0.70 | **0.958** | **0.000** | 0.99 |

Overall coverage is stuck near 0.96 no matter what is asked for, and active
coverage goes to **zero**: the method emits the singleton {inactive} for
essentially every compound, and is "right" 96% of the time because this
particular scaffold split left a test set that is only 3.8% active.

This is exactly the predicted failure. Conformal prediction needs calibration
and test compounds to be exchangeable; a scaffold split is constructed to
violate that, so the coverage guarantee does not transfer — and it fails
silently, producing confident-looking sets rather than an error. **Conformal
prediction does not rescue a model asked to extrapolate to new chemistry.**

## 3. The applicability domain: a real but modest effect

Domain = mean Tanimoto similarity to the 5 nearest training compounds, with the
threshold set at the 10th percentile of the training set's own
nearest-neighbour similarity. **No labels are used to set it** — a domain tuned
on test accuracy is circular.

10 scaffold splits, in-domain vs abstained:

| Measure | Retained | Abstained | Gain | sd of gain |
|---|---:|---:|---:|---:|
| Balanced accuracy | **0.629** | **0.526** | **+0.102** | 0.086 |
| AUROC | 0.881 | 0.844 | +0.037 | 0.074 |
| Accuracy | 0.889 | 0.871 | +0.019 | 0.049 |
| Brier | 0.0968 | 0.0931 | **−0.004** | 0.017 |

**Outside the domain the model sits at 0.526 balanced accuracy — essentially the
0.5 coin-flip line.** Inside it reaches 0.629. That is the applicability domain
doing its job: it identifies where thresholded predictions carry information and
where they do not.

Three honest qualifications:

- **The spread is large.** The balanced-accuracy gain is +0.102 with a standard
  deviation of 0.086 across splits. The effect is in the expected direction in
  most runs, but a single split can show the opposite, and this is a suggestive
  result rather than a tight one.
- **Brier score shows no benefit at all** (−0.004 ± 0.017). Probability quality
  is not better in-domain even though decision quality is.
- **Raw accuracy nearly misses it** (+0.019). On a 14%-active test set accuracy
  is dominated by prevalence: a block with fewer actives scores well by
  predicting "inactive" more often. Judged on accuracy alone, an earlier
  single-split run showed the domain *hurting* (−0.6 points) purely because the
  abstained block happened to have fewer actives. **The choice of metric
  reversed the conclusion**, which is why balanced accuracy and AUROC are
  reported alongside, and why `tests/test_qsar.py` pins the prevalence effect.

Per-bin accuracy by chemical distance is in `results/similarity_bins.csv`. It
does not decay monotonically with similarity, which is worth saying plainly: the
domain separates usable from unusable at the threshold, but "more similar" does
not reliably mean "more accurate" compound by compound.

## What's real vs synthetic

**Everything is real.** Real Tox21 measurements, real SMILES, real RDKit
Bemis-Murcko scaffolds, real Morgan fingerprints, real Tanimoto similarity. The
conformal implementation is from scratch, including the finite-sample
`ceil((n+1)(1-alpha))/n` quantile correction, and the test suite verifies the
coverage guarantee on synthetic exchangeable data where the correct answer is
known analytically — that is the only place a simulation appears, and it is used
to test the code rather than to produce a result.

No number in this README is hand-entered; `scripts/run_analysis.py` writes all
of them to `results/`.

## Limitations

- **One endpoint.** SR-MMP. The split gap and domain behaviour will differ
  across the other eleven Tox21 assays; `--endpoint` runs them but they are not
  reported here.
- **One model class.** A random forest on fingerprints. A graph neural network
  would change the absolute numbers; whether it changes the random-vs-scaffold
  *gap* is the interesting question and is not tested.
- **The domain is similarity-based only.** Descriptor-space distance, model
  variance across trees, and conformal set size are all alternative domain
  definitions, and they do not always agree.
- **The abstention effect is modest relative to its spread.** Ten splits is
  enough to establish direction, not magnitude.

## Layout

```
data/tox21.csv              real Tox21 benchmark, cached for reproducibility
src/qsar/data.py            loading, RDKit featurisation, Murcko scaffolds
src/qsar/splits.py          random vs scaffold splits, overlap diagnostics
src/qsar/conformal.py       inductive conformal, marginal and Mondrian
src/qsar/applicability.py   Tanimoto k-NN domain, abstention analysis
src/qsar/experiment.py      the three experiments, repeated over seeds
scripts/run_analysis.py     run everything, write results/
results/                    committed measured outputs
tests/                      23 tests, including the conformal coverage guarantee
```

MIT licensed.
