# fast-classifier

**A universal image classifier that runs on a plain CPU, offline, and gets
better with use.** A frozen, general-purpose *eye* (Google's SigLIP 2, run
with ONNX Runtime) turns images into fingerprints; a tiny *judge* that you
train on your own examples turns fingerprints into class probabilities; and
a careful *self-improvement loop* retrains the judge on new confirmed examples
— and only keeps the new judge if it is measurably better.

> **Status: lab project, under construction.** The design below is decided
> and every number in this README was measured. The library code is being
> written now (see [Roadmap](#roadmap)); the API shown is the planned one.

```
 images ──► EYE (SigLIP 2, frozen) ──► fingerprints ──► JUDGE (yours) ──► {class: probability}
                                                            ▲
                       your confirmations & corrections ────┘  (self-improvement, gated)
```

- **In:** a series of images (for example 3 frames of a video).
- **Out:** a probability distribution over *your* classes. Nothing else — no
  thresholds, no actions. What to do with a 55 % "fight" is your app's call.
- **Needs:** Python 3.12, ~90 MB of libraries (onnxruntime, numpy, Pillow),
  a 372 MB model file downloaded once. No GPU, no network at run time, no
  PyTorch at run time.

---

## Contents

1. [Why this exists](#why-this-exists)
2. [How it works](#how-it-works)
   - [The eye](#1-the-eye-siglip-2-naflex-frozen)
   - [The fingerprint](#2-the-fingerprint)
   - [The judge](#3-the-judge-one-layer-yours)
   - [Training](#4-training)
   - [Self-improvement](#5-self-improvement)
3. [The lab notebook: what we tried and measured](#the-lab-notebook)
4. [Fixed parameters](#fixed-parameters)
5. [What a task looks like on disk](#what-a-task-looks-like-on-disk)
6. [Planned API](#planned-api)
7. [Limits](#limits-read-before-using)
8. [Roadmap](#roadmap)
9. [Credits and licences](#credits-and-licences)

---

## Why this exists

It started inside a production app for boxing events. Videomakers drop short
clips into a folder during the evening, and each clip has to be sorted on
arrival: **fight, ring entrance, verdict, audience, other**. A cloud
vision-language model did the job well — but the sorting must keep working
**with no network**, and the system should **learn from the operator's own
corrections**, evening after evening.

So the question became: *what is the smallest, fastest thing that classifies
these frames well on an ordinary laptop CPU, and can improve itself without
ever getting worse?* This repository is the answer, written as a general
tool. Nothing in it is about boxing: the boxing classes are just one task
that a user trained.

---

## How it works

### 1. The eye: SigLIP 2 NaFlex, frozen

The eye is the **image half** of [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-naflex)
(Google, Apache 2.0), base size, patch 16, *NaFlex* variant:

| | |
|---|---|
| Layers | 12 transformer layers (attention + MLP) + an attention-pooling head |
| Weights | 92.9 M (the text half, 282 M, is removed — we never need it) |
| File | 372 MB, 32-bit floats, ONNX |
| Output | one 768-number fingerprint per image |

**It is never trained here.** Google trained it on billions of images, so it
already "sees" people, rings, crowds, products, rooms… We only read its
output.

#### NaFlex: the image keeps its shape

Most image models squash or crop every picture into a square. A vertical
phone video then loses its top and bottom (CLIP, for example, keeps only the
middle 56 % of a 9:16 frame). **NaFlex keeps the native aspect ratio:**

1. **Resize without distortion.** The image is scaled so that it fits in at
   most **256 patches of 16×16 pixels**, keeping its shape. A 640×1138
   vertical frame becomes 192×336 px = **12 × 21 patches** (252). A 16:9
   horizontal one becomes **21 × 12**. A 3:2 photo, **19 × 13**. Unused slots
   up to 256 are padding, and a mask tells the network to ignore them.
2. **Each patch → 768 numbers**, through the same matrix for every patch.
3. **Each patch learns where it is.** During training the network learned a
   **16 × 16 map of positions** ("top-left", "centre", …). For a 12 × 21 grid
   that map is **resized like a small picture** — stretched from 16 to 21
   rows, squeezed from 16 to 12 columns — so every patch gets the right
   "where am I". Think of a theatre seating plan of 16 rows × 16 seats,
   redrawn for a hall of 21 rows × 12 seats.
4. **The rest doesn't care about shape.** Attention sees a list of 256
   items; the pooling head summarises the real (non-padding) patches into
   the fingerprint.

#### Why there is no PyTorch at run time

The network was exported from PyTorch to **ONNX** (an open file format for
neural networks) and runs on **ONNX Runtime** (Microsoft's engine, ~49 MB,
Windows/macOS/Linux). Two things had to be solved to make that exact:

- **The position resize was moved out of the network.** It depends on each
  image's grid, which ONNX exporters handle badly. But it is *linear*: the
  resized map is `A_h · P · A_wᵀ`, where `A_n` are small interpolation
  matrices (n × 16). We compute them once (with PyTorch, at build time) for
  n = 1…256, ship them in a 3 MB file, and apply them with numpy. Checked
  against PyTorch on **all 1,466 possible grids**: identical (≤ 1e-6) on
  every grid at least 2 patches wide. Grids 1 patch wide — an image **128
  times taller than wide**, a ribbon no camera produces — take a different
  path inside PyTorch and are **rejected** with a clear error instead.
- **Image preparation was rewritten in numpy + Pillow** (resize, scale to
  [-1, 1], cut into patches). It matches the official Hugging Face
  preprocessor to 1e-7.

End to end, ONNX Runtime gives the same fingerprint as PyTorch (difference
≤ 3e-5) and **the same answer on every one of 352 test videos**.

### 2. The fingerprint

768 numbers, normalised to length 1. Images that look alike in meaning have
fingerprints that point in similar directions. Because the eye is frozen,
**a fingerprint never changes**: we compute it once per image and store it.
That is what makes retraining take seconds, and what lets the tool keep
**fingerprints instead of images** (3 KB instead of ~100 KB, and no photos
of people in the tool's data).

### 3. The judge: one layer, yours

The judge is a **multinomial logistic regression**: a single layer of K
neurons, one per class.

```
fingerprint (768) ──► neuron "fight"    : 768 weights + 1 bias ──► vote ┐
                  ──► neuron "entrance" : 768 weights + 1 bias ──► vote ├─► ÷ T ──► softmax ──► probabilities
                  ──► …                                                 ┘
```

- Each neuron multiplies the 768 numbers by its 768 weights, adds its bias:
  that is its **vote** (logit).
- **Softmax** turns votes into percentages that sum to 100. Only the gaps
  between votes matter: one point of gap ≈ 2.7× more likely.
- **T (temperature)** is one number for the whole judge that divides all
  votes before softmax. It does not change *which* class wins; it changes
  *how sure* the judge says it is. It is tuned so that "80 %" really means
  "right about 8 times out of 10".
- With several images per example, the judge **averages the probabilities**
  of the images.

For 5 classes the judge is 5 × 768 + 5 = **3,845 numbers** — a few KB.
More classes = more neurons, nothing else changes. It can only draw
"straight cuts" between classes in fingerprint space, which is enough when
the eye already separates them well (it does, see the notebook) and is the
safe choice with a few hundred examples.

### 4. Training

Only the judge is trained. Steps:

1. **Check the data.** Every class needs at least 20 examples (warning
   below 50). An *example* is a set of images with one label (e.g. 3 frames
   of one video); a *group* is optional (e.g. the evening it comes from).
2. **Split 70 / 15 / 15** into *training*, *validation* and *test*,
   **by example** (frames of the same video never end up in different
   parts — they are near-duplicates and would inflate the scores), stratified
   by class, with a fixed seed. An example's part never changes afterwards.
3. **Balance the classes automatically.** Rare classes would otherwise be
   ignored (in our boxing data 62 % of videos are fights, so "always fight"
   is already 62 % right). Each class gets the weight
   `total ÷ (K × examples of that class)`, so **every class counts the same
   in total**. With our data a verdict counts ~9 times a fight. Nothing is
   duplicated or deleted; and balancing cannot *create* variety, which is
   why there is a minimum per class.
4. **Learn the weights.** Start from zero; repeatedly compute the error
   (cross-entropy, class-weighted, plus an L2 brake on weight size) and move
   every weight a little in the direction that lowers it (L-BFGS). Stop when
   the error no longer goes down. For a single layer this problem has **one
   best solution** (it is convex): same data → same judge, every time. It
   takes ~40 passes over the data and well under a second.
5. **Choose the two knobs on validation**: the L2 brake (this is what
   prevents learning by heart — not the number of passes) and the
   temperature T.
6. **Report on test**, data the judge never saw and no choice was made on:
   per-class accuracy, the mean of per-class accuracy, the confusion matrix,
   how honest the percentages are, and a table *"if your app used a
   threshold of 50 / 60 / 70 / 80 %, this many would be decided and this
   many wrong"* — so the app can choose its own threshold.
7. **Save** the judge as a new version (weights + a JSON with its metrics,
   the data it was trained on and the eye it belongs to).

### 5. Self-improvement

The app reports what its users confirm or correct; the tool decides,
conservatively, when a better judge exists.

```
classify(images, id) ──► probabilities, immediately
        │  the fingerprint waits "pending" (30 days; never confirmed → discarded)
        ▼
confirm(id, class)  ──► becomes an example, assigned for ever to training/validation/test
        │
ready()  ── new examples ≥ max(50, 20 % of the dataset)?
        │
improve()  (the app calls it at a quiet moment — e.g. end of a working session)
   1. train a CANDIDATE on old + new training data, knobs on old + new validation
   2. compare OLD vs CANDIDATE on the test set — old + new — that NEITHER has seen
   3. promote only if the mean per-class accuracy is HIGHER
      and no class (≥ 5 test examples) drops more than 10 points; on a tie, keep the old
   4. save the candidate as a version either way; switch the active judge atomically
   5. log the decision
```

Rules that keep the loop from making itself worse:

- **Silence is never a label.** A prediction nobody looked at is not "right";
  treating it so would teach the judge its own unnoticed mistakes.
- Three kinds of example: **correction** (the user changed the class),
  **explicit confirmation**, **implicit confirmation** (the class was left
  unchanged after the user worked on the item). Implicit confirmations are
  the old judge's own answers, so they go to training and validation but
  **never to the test set** — there they would make the old judge look
  perfect and block every honest improvement.
- **Classes never change by themselves.** An example with an unknown class is
  refused; changing classes is a new setup by a person.
- **Every version is kept**; going back is one command.
- **The judge remembers its eye** (SHA-256): a judge is refused if the eye on
  disk is a different one.

---

## The lab notebook

Everything below was measured on real data: **352 short videos from three
boxing evenings** (A: 72, B: 209, C: 71), labelled by a person, 3 frames per
video at 10 / 50 / 90 % of its length, on a laptop **Intel i9-12900H CPU,
16 GB RAM, no GPU**. Where accuracy is quoted with "decided" and "silent
errors", the measurement used the host app's rule (a class is *decided* above
60 %; below, a human looks) — the tool itself never applies a threshold.

### Step 1 — Which family of model?

| Approach | Result | Verdict |
|---|---|---|
| Small local vision-language model (2 B params, llama.cpp, CPU) | ~35 s per video; sent some videos to "other" by mistake | too slow, too risky |
| CLIP B/32, zero-shot with class sentences | 43 / 71 on evening C | weak |
| CLIP B/32 + a trained judge | 60 / 71 on C; more confirmed videos → steadily better | good idea |
| **SigLIP 2 NaFlex + judge** | **62 / 71** on C, **198 / 209** on B; audience 27/28 vs 19/28 for CLIP | **best** |
| SigLIP 2 zero-shot with CLIP's sentences | 20 / 71 | the judge is essential |

The key lesson: **a frozen general eye + a small trained judge** beats both
hand-written class sentences and a small generative model, and it keeps
improving as confirmed examples accumulate.

### Step 2 — Can a language model improve the eye by editing its weights?

We reproduced the method of *"Language Models Can Rewrite Their Own
Weights"* (arXiv 2611.21885): a language model (Claude Fable 5.2) inspects
CLIP's internal activations, forms hypotheses and edits a few weights by hand
(rank-one edits, bias shifts), under a budget of 20 paired tests and with a
held-out reserve. Two independent sessions found the same thing: CLIP already
*sees* the difference between a fight and a verdict, but its read-out is
biased towards "verdict" on any ring scene with a referee. The edits removed
that bias: **43 → 57–60 / 71 without a judge**. **With a judge: no gain** —
the judge's per-class biases already do exactly that recalibration. Lesson:
on this task, editing the eye buys nothing a judge doesn't.

### Step 3 — Making SigLIP light

Measured with the judge, temperature 0.5, on evenings B and C:

| Version | Disk | Memory | Time / video | Answers vs full model |
|---|---|---|---|---|
| Full SigLIP 2 (image + text), 32-bit, PyTorch | 1,501 MB | 1,927 MB | 0.59 s | — |
| **Image half only**, 32-bit, PyTorch | 372 MB | 772 MB | 0.61 s | **identical** |
| Image half, 16-bit float | 186 MB | 565 MB | **2.74 s** | identical, but this CPU has no 16-bit float units: it converts back and forth |
| Image half, 8-bit integers, all layers | 140 MB | 652 MB | 0.38 s | **13 silent errors** (was 1), one item misfiled |
| Image half, 8-bit, 12 of 72 matrices kept 32-bit | 193 MB | 682 MB | 0.43 s | same quality — but uses a PyTorch module being deprecated |
| **Image half, 32-bit, ONNX Runtime, numpy preprocessing** | 372 MB | **586 MB** | **0.32 s** | **identical, no PyTorch loaded** |

Why plain 8-bit failed: a few patches and channels inside transformers carry
**huge activations** (here up to ~1,800× the typical value — a known
phenomenon). With one 8-bit scale for a whole input, those few values set the
scale and every normal value rounds to zero. SmoothQuant (moving the
difficulty from activations into weights, tuned per matrix) fixed most of it;
keeping the 12 most sensitive matrices in 32-bit fixed the rest. The proper
cure — one scale per patch — exists, but PyTorch's integer kernel on this
CPU ran it 50× slower than 32-bit. ONNX Runtime then made the question moot:
32-bit, exact, and faster than any 8-bit variant we had.

### Step 4 — What we decided

- Eye = SigLIP 2 image half, 32-bit, **ONNX Runtime + numpy**. PyTorch only
  to build the eye.
- Judge = one layer, trained in numpy; thresholds belong to the app.
- **No data augmentation**: datasets grow only with real, labelled data.
- Store fingerprints, not images; a task is a folder (SQLite + small files).

---

## Fixed parameters

These are part of the tool, not settings. Changing one requires a new
measurement.

| Parameter | Value |
|---|---|
| Eye | SigLIP 2 B/16 NaFlex, image half, 32-bit, ONNX Runtime (CPU) |
| Preprocessing | native aspect, ≤ 256 patches of 16 px, bilinear resize, values in [-1, 1] |
| Fingerprint | 768 numbers, L2-normalised |
| Judge | 1 linear layer 768 → K + softmax, zero-initialised |
| Loss | class-weighted cross-entropy, weight = N / (K × N_class) on the training part, + L2 on weights (not biases) |
| Optimiser | full-batch L-BFGS, history 10, ≤ 300 iterations, stop at change < 1e-9 or gradient < 1e-7 |
| L2 brake | best of {1e-4, 1e-3, 1e-2, 3e-2, 1e-1} on validation (mean per-class accuracy, then loss) |
| Temperature T | best of {2, 1.5, 1, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05} on validation (loss) |
| Several images | mean of probabilities after T |
| Split | 70 / 15 / 15 by example, stratified by class, fixed seed, permanent |
| Minimum per class | 20 examples (warning below 50) |
| Retrain trigger | new examples ≥ max(50, 20 % of the dataset) |
| Promotion | higher mean per-class accuracy on test, no class (≥ 5 test examples) down > 10 points; tie → keep old |
| Pending predictions | kept 30 days, then discarded |

---

## What a task looks like on disk

```
my-task/
├── task.json         classes (with descriptions), images per example, eye SHA-256, parameter version
├── examples.sqlite   examples: id, class, group, part, kind, date, source (+ SHA-256), fingerprints
├── judges/
│   ├── v001.npz      weights, biases, T
│   └── v001.json     metrics, training data, outcome (promoted / discarded)
├── active.json       which judge is in use
└── log.jsonl         every decision, one line, append-only
```

Images stay wherever the user keeps them; the task stores their
fingerprints and a reference (path + SHA-256), only needed if the eye were
ever replaced.

---

## Planned API

*(Being implemented — names may still change.)*

```python
from fast_classifier import Task

task = Task.open("my-task")

probs = task.classify(images, id="item-123")   # {"fight": 0.81, "verdict": 0.12, ...}
task.confirm("item-123", "verdict")             # a user corrected or confirmed it

if task.ready():
    outcome = task.improve()                    # promoted / discarded, with metrics
```

```bash
fast-classifier download-eye                   # once: 372 MB, verified with SHA-256
fast-classifier new my-task --classes fight,entrance,verdict --images-per-example 3
fast-classifier add my-task --from examples.csv          # example, image paths, class, group
fast-classifier train my-task                            # judge v001 + report
fast-classifier classify my-task path/to/images/
fast-classifier versions my-task / activate my-task v002
```

---

## Limits (read before using)

- It recognises **what kind of scene** an image shows. It does not count,
  read text, find tiny details, or understand **motion** (images are judged
  one by one).
- **It needs examples.** ~20 per class minimum; more and more varied is
  better. There is no zero-shot mode.
- Measured on one domain (boxing evenings, vertical phone video). For another
  task, trust your own test report, not ours.
- Images 128× taller than wide (or more) are rejected.

---

## Roadmap

| Step | |
|---|---|
| A.1 | project skeleton (uv, ruff, mypy strict, pytest, gitleaks) |
| A.2 | eye factory (dev only): SigLIP 2 → ONNX + position matrices + checks + manifest |
| A.3 | eye at run time: download + SHA-256, images → fingerprints, no PyTorch |
| A.4 | datasets: input formats, checks, fingerprint store, permanent split |
| A.5 | judge training in numpy (must match the PyTorch reference on 352 videos) |
| A.6 | test report, incl. the "if you chose threshold X" table |
| A.7 | classify: images → probabilities |
| A.8 | self-improvement loop, versions, rollback, thread safety |
| A.9 | Python library + command line |
| A.10 | tests (synthetic images only — no real frames in this repository) |
| A.11 | documentation |
| A.12 | end-to-end check on the 352 videos, as a user would |
| A.13 | first release, with the eye attached |

---

## Credits and licences

- **SigLIP 2** — Google, *SigLIP 2: Multilingual Vision-Language Encoders with
  Improved Semantic Understanding, Localization, and Dense Features* (2025);
  weights `google/siglip2-base-patch16-naflex`, Apache License 2.0. The eye
  file distributed by this project is a conversion of those weights.
- **ONNX Runtime** — Microsoft, MIT License.
- **"Language Models Can Rewrite Their Own Weights"** — arXiv 2611.21885, the
  method reproduced in step 2 of the notebook.
- This repository's own licence: to be decided.
