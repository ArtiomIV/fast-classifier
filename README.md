# fast-classifier

**A universal image classifier that runs on a plain CPU, offline, and gets
better with use.** A frozen, general-purpose *eye* (Google's SigLIP 2, run
with ONNX Runtime) turns images into fingerprints; a tiny *judge* that you
train on your own examples turns fingerprints into class probabilities; and
a careful *self-improvement loop* retrains the judge on new confirmed examples
— and only keeps the new judge if it is measurably better.

> **Status: version 0.1.1.** The library works end to end
> and every number in this README was measured — including the full real
> dataset it was built for: **1,698 videos from 14 evenings**
> ([Results on the full dataset](#results-on-the-full-dataset)). The eye is
> attached to the [v0.1.0 release](https://github.com/ArtiomIV/fast-classifier/releases/tag/v0.1.0)
> and downloads by itself the first time it is needed (see [Using it](#using-it)).

```
 images ──► EYE (SigLIP 2, frozen) ──► fingerprints ──► JUDGE (yours) ──► {class: probability}
                                                            ▲
                       your confirmations & corrections ────┘  (self-improvement, gated)
```

- **In:** a series of images (for example 5 frames of a video).
- **Out:** a probability distribution over *your* classes. Nothing else — no
  thresholds, no actions. What to do with a 55 % "fight" is your app's call.
- **Needs:** Python 3.12, ~90 MB of libraries (onnxruntime, numpy, Pillow),
  a 371 MB model file downloaded once (by itself, verified with SHA-256). No
  GPU, no network after that first download, no PyTorch at run time.

---

## Contents

1. [Why this exists](#why-this-exists)
   - [What it can be used for](#what-it-can-be-used-for)
2. [How it works](#how-it-works)
   - [Before and after](#before-and-after-what-we-changed-in-siglip-2)
   - [The eye](#1-the-eye-siglip-2-naflex-frozen)
   - [The fingerprint](#2-the-fingerprint)
   - [The judge](#3-the-judge-one-layer-yours)
   - [Training](#4-training)
   - [Self-improvement](#5-self-improvement)
3. [The maths](#the-maths) — softmax and T, class balancing, the loss and its gradient, L-BFGS, knob choice, promotion
4. [The lab notebook: what we tried and measured](#the-lab-notebook)
5. [Fixed parameters](#fixed-parameters)
6. [What a task looks like on disk](#what-a-task-looks-like-on-disk)
7. [What makes it work well](#what-makes-it-work-well) — distinct classes, and the trouble with "everything else"
8. [Preparing your dataset](#preparing-your-dataset) — from a folder of frames to a trained judge
9. [Using it](#using-it)
10. [How we tested it](#how-we-tested-it)
11. [Results on the full dataset](#results-on-the-full-dataset) — 14 evenings, 1,698 videos
12. [End-to-end on real data](#end-to-end-on-real-data) — the first 352 videos (incl. 3 frames or 5)
13. [Limits](#limits-read-before-using)
14. [Development](#development)
15. [Roadmap](#roadmap)
16. [Credits and licences](#credits-and-licences)

---

## Why this exists

It started inside a production app for boxing events. Videomakers drop short
clips into a folder during the evening, and each clip has to be sorted on
arrival: **fight, corner, ring entrance, verdict, audience, other**. A cloud
vision-language model did the job well — but the sorting must keep working
**with no network**, and the system should **learn from the operator's own
corrections**, evening after evening.

So the question became: *what is the smallest, fastest thing that classifies
these frames well on an ordinary laptop CPU, and can improve itself without
ever getting worse?* This repository is the answer, written as a general
tool. Nothing in it is about boxing: the boxing classes are just one task
that a user trained.

### What it can be used for

Any job of the form **"look at one picture (or a few) and say which of my
categories it belongs to"**, where the categories are about *what the scene
shows*. The eye was trained by Google on a very broad set of images; the
judge is the only part that learns your categories. For example:

| Task | Classes (yours) | Images per example |
|---|---|---|
| Sorting the clips of an event as they arrive | fight · corner · entrance · verdict · audience · other | 5 frames of the clip |
| Routing incoming product photos | front · back · detail · packaging · damaged | 1 photo |
| Quality control on a production line | good · scratch · dent · missing part | 1–3 photos from fixed cameras |
| Camera traps | empty · deer · boar · fox · person | a burst of 3 shots |
| Document intake | ID card · invoice · receipt · handwritten note | 1 scan |
| Tagging video archives | studio · outdoor · crowd · close-up · graphics | 3–5 frames |

What you set, once per task:

- **the classes** (at least 2), each with an optional description (Python
  API: `Task.create(folder, [("fight", "two boxers exchanging punches"), …])`;
  the command line takes the names);
- **how many images make one example** (1 to 64): a photo, a burst, the
  frames of a video. Fewer is allowed for a given example (a very short
  video), never more;
- **the groups** of your examples (optional, recommended): what makes some
  examples near-copies of each other — the same evening, the same camera,
  the same production batch;
- in *your* app, not in the tool: **the confidence threshold** under which a
  person decides. The tool only returns probabilities, with a report that
  shows what each threshold would give.

What it is **not** for: counting, reading text, finding tiny details,
understanding motion, locating things in the image (no boxes, no masks).
See [Limits](#limits-read-before-using).

---

## How it works

### Before and after: what we changed in SigLIP 2

![SigLIP 2 NaFlex as published](docs/img/before.svg)

![fast-classifier](docs/img/after.svg)

| | Before (as published) | After (fast-classifier) | Why |
|---|---|---|---|
| Text half | 282 M weights, 1.13 GB (a 256,000-piece vocabulary alone is 0.79 GB) | **removed** | with a trained judge the text half is never used; fingerprints stay identical (difference 0) |
| Position resize | inside the network, depends on each image's grid | **outside**: `P̃ = A_rows · P · A_colsᵀ` in numpy, matrices built once with PyTorch's own kernel | ONNX exporters handle value-dependent resizes badly; the resize is linear, so it is exact outside (≤ 2e-6 on 1,211 grids) |
| Runtime | PyTorch + transformers (~580 MB of libraries) | **ONNX Runtime** (49 MB) + numpy + Pillow | same answers on 352 videos, half the time, a sixth of the libraries, macOS/Linux too |
| Image preparation | transformers' processor | **numpy + Pillow**, ~40 lines | equal to 1e-7; drops transformers (and the PyTorch it imports) |
| Precision | 32-bit | **32-bit** (16-bit and 8-bit were measured and rejected, see the notebook) | the CPU has no 16-bit units; plain 8-bit breaks on outlier activations |
| On top | similarity with hand-written sentences | **a judge trained on your examples** | 20/71 → 62/71 on our task |
| Learning | none | **gated self-improvement** | the judge improves with confirmed examples, never gets worse |

Nothing inside the 12 layers was changed: the eye's weights are exactly
Google's. (We also tried letting a language model edit them by hand — step
2 of the notebook — and it bought nothing a judge doesn't.)


### 1. The eye: SigLIP 2 NaFlex, frozen

The eye is the **image half** of [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-naflex)
(Google, Apache 2.0), base size, patch 16, *NaFlex* variant:

| | |
|---|---|
| Layers | 12 transformer layers (attention + MLP) + an attention-pooling head |
| Weights | 92.9 M (the text half, 282 M, is removed — we never need it) |
| File | 371 MB, 32-bit floats, ONNX (no build metadata) |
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
   below 50). An *example* is a set of 1 to N images with one label (e.g. 3
   frames of one video; N is chosen when the task is created, and a very
   short video may give fewer frames); a *group* is optional: examples that
   resemble each other because they come from the same source (the same
   evening, patient, camera, production batch…). The tool does not know what
   a group is; it keeps a group together when it tests, and reports per group.
2. **Split 70 / 15 / 15** into *training*, *validation* and *test*,
   **by example** (frames of the same video never end up in different
   parts — they are near-duplicates and would inflate the scores), stratified
   by class, with a fixed seed. An example's part never changes afterwards.
3. **Balance the classes automatically.** Rare classes would otherwise be
   ignored (in our boxing data 56 % of videos are fights, so "always fight"
   is already 56 % right). Each class gets the weight
   `total ÷ (K × examples of that class)`, so **every class counts the same
   in total**. With our data a verdict counts ~8 times a fight. Nothing is
   duplicated or deleted; and balancing cannot *create* variety, which is
   why there is a minimum per class.
4. **Learn the weights.** Start from zero; repeatedly compute the error
   (cross-entropy, class-weighted, plus an L2 brake on weight size) and move
   every weight a little in the direction that lowers it (L-BFGS). Stop when
   the error no longer goes down. For a single layer this problem has **one
   best solution** (it is convex): same data → same judge, every time. It
   takes ~40 passes over the data and well under a second.
5. **Choose the two knobs by cross-validation** on the *learning pool*
   (training + validation, 85 %): the L2 brake (this is what prevents
   learning by heart — not the number of passes) and the temperature T. The
   pool is cut into 5 folds; each fold is answered by a judge that learned
   from the other four, so every example gets an *out-of-fold* answer from a
   judge that never saw it, and the knobs are chosen on all of those answers
   — not on a few dozen. Implicit confirmations are learned from but never
   scored. How the 5 folds are cut:
   - **every example has a group and there are ≥ 5 groups**: whole groups
     are packed into the folds — largest group first, each into the fold
     that is the smallest at that moment. A group is never split, so the
     judge is always answered on groups it never saw (for us: evenings it
     never saw — the real case); the folds come out about the same size
     whether there are 11 groups or 300;
   - **otherwise**: 5 folds drawn at random, stratified by class.

   The out-of-fold answers are also kept as a second report (below).
6. **Report on test**, data the judge never saw and no choice was made on:
   per-class accuracy, the mean of per-class accuracy, the confusion matrix,
   how honest the percentages are, and a table *"if your app used a
   threshold of 50 / 60 / 70 / 80 %, this many would be decided and this
   many wrong"* — so the app can choose its own threshold. With groups, the
   same per group.
   **And the out-of-fold report**: the same metrics on the out-of-fold
   answers of the whole pool (6× more examples than the test part). With
   groups it is the honest *new-group* score — per group: right, decided
   wrong and left to a person at each threshold — because the test part
   shares its groups with the pool. Plus the **list of out-of-fold mistakes,
   most confident first**: a judge that never saw an example is very sure
   of another class — the first place to look for wrong labels.
7. **Save** the judge as a new version (weights + a JSON with its metrics,
   the data it was trained on and the eye it belongs to). The saved judge
   learns from the **whole learning pool** (85 %) with the chosen knobs; the
   **test part is never learned from**.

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
   1. CANDIDATE: knobs by cross-validation on old + new learning pool, then learns from all of it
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
- **Send the right kind (a rule for the app).** If an app sends *only the
  corrections* as explicit and everything else as implicit, the only explicit
  examples that reach the test set are the ones the old judge got wrong: the
  test then looks bad for the old judge and promotion becomes too easy. A
  person who looked at an item and agreed with it is an **explicit**
  confirmation; use implicit only for items nobody really checked but whose
  class nobody changed while working on them.
- **Classes never change by themselves.** An example with an unknown class is
  refused; changing classes is a new setup by a person.
- **Every version is kept**; going back is one command.
- **The judge remembers its eye** (SHA-256): a judge is refused if the eye on
  disk is a different one. (An eye whose file differs only in build metadata
  keeps the identity of the one it was cleaned from: see
  [Development](#development).)

---

## The maths

Notation: an example $e$ has images $1 \dots n_e$ ($1 \le n_e \le N$); image
$i$ has fingerprint $x_i \in \mathbb{R}^{768}$, $\lVert x_i \rVert = 1$;
there are $K$ classes; the judge is $W \in \mathbb{R}^{K \times 768}$,
$b \in \mathbb{R}^{K}$ and the temperature $T > 0$.

### 1. From an image to a fingerprint

NaFlex picks the target size $(H', W')$, both multiples of 16, that keeps
the aspect ratio and fits the patch budget — the largest scale $s$ with

$$
\left\lceil \tfrac{sH}{16} \right\rceil \cdot \left\lceil \tfrac{sW}{16} \right\rceil \le 256
$$

(found by bisection, as in transformers). The image becomes
$r \times c$ patches of $16 \times 16 \times 3 = 768$ values in $[-1, 1]$.
The learned $16 \times 16$ position map $P$ (768 numbers per cell) is resized
to $r \times c$ with antialiased bilinear interpolation, which is linear and
separable:

$$
\tilde P = A_r \, P \, A_c^{\top}, \qquad A_n \in \mathbb{R}^{n \times 16}
$$

The matrices $A_1 \dots A_{256}$ are computed once by pushing the basis
vectors $e_1 \dots e_{16}$ through PyTorch's own `F.interpolate`, so the
result matches PyTorch to $10^{-6}$. The eye turns patches + $\tilde P$ into
a 768-number output, normalised to length 1: the fingerprint $x$.

### 2. From fingerprints to probabilities (the judge)

$$
z_i = W x_i + b \qquad
p_{i,c} = \frac{e^{z_{i,c}/T}}{\sum_{j=1}^{K} e^{z_{i,j}/T}} \qquad
P_{e,c} = \frac{1}{n_e} \sum_{i \in e} p_{i,c}
$$

$z_{i,c}$ is class $c$'s *vote* for image $i$; the softmax turns votes into
percentages (only the gaps between votes matter: one point of gap ≈ 2.7×
more likely); $T$ divides every vote — it changes how sure the judge says it
is, not which class wins for one image; an example's answer $P_e$ is the
mean over its images. That is the tool's whole output.

### 3. Class balancing

With $N_c$ training images of class $c$ and $N = \sum_c N_c$:

$$
w_c = \frac{N}{K \, N_c} \qquad \Longrightarrow \qquad w_c \, N_c = \frac{N}{K} \ \text{ for every class}
$$

Every class weighs the same in total. In our boxing data a verdict image
weighs ~8 times a fight image (951 fights, 113 verdicts).

### 4. The loss

Training uses each image as a sample carrying its example's label $y_i$,
at $T = 1$:

$$
\mathcal{L}(W, b) \;=\;
\underbrace{\frac{\sum_i w_{y_i} \left(-\log p_{i, y_i}\right)}{\sum_i w_{y_i}}}_{\text{class-weighted cross-entropy}}
\;+\;
\underbrace{\lambda \, \lVert W \rVert_F^2}_{\text{L2 brake (not on } b\text{)}}
$$

The first term is small when the judge gives the right class a high
probability; the second keeps the weights small so the judge does not learn
the training images by heart. $\mathcal{L}$ is **convex**: one minimum, so
the same data always give the same judge.

Its gradient (what tells each weight which way to move), with
$\bar w_i = w_{y_i} / \sum_j w_{y_j}$ and $\mathbf{1}_{y_i}$ the one-hot vector
of the true class:

$$
\frac{\partial \mathcal{L}}{\partial W} = \sum_i \bar w_i \left(p_i - \mathbf{1}_{y_i}\right) x_i^{\top} + 2 \lambda W
\qquad
\frac{\partial \mathcal{L}}{\partial b} = \sum_i \bar w_i \left(p_i - \mathbf{1}_{y_i}\right)
$$

(checked against finite differences to $10^{-6}$ in the tests.)

### 5. How the weights are corrected: L-BFGS

There is **no learning rate**. All parameters $\theta = (W, b)$ start at
zero; at each iteration $k$, with gradient $g_k = \nabla \mathcal{L}(\theta_k)$:

1. **Direction** $d_k = -H_k g_k$, where $H_k$ approximates the inverse
   curvature of $\mathcal{L}$ from the last $m = 10$ steps
   $s_j = \theta_{j+1} - \theta_j$ and gradient changes $y_j = g_{j+1} - g_j$
   (the *two-loop recursion*, starting from $H^0 = \frac{s^{\top} y}{y^{\top} y} I$).
   A pair is kept only if $s_j^{\top} y_j > 0$; if $d_k$ does not go downhill,
   the memory is cleared and $d_k = -g_k$.
2. **Step size by line search (Armijo)**: try $t = 1$ (on the very first
   step $t = \min(1, 1/\lVert g_0 \rVert_1)$) and halve it until
   $$\mathcal{L}(\theta_k + t\,d_k) \le \mathcal{L}(\theta_k) + 10^{-4}\, t\, g_k^{\top} d_k$$
3. **Update** $\theta_{k+1} = \theta_k + t\, d_k$.
4. **Stop** when $\max |g| \le 10^{-7}$, or the loss or the step changes by
   less than $10^{-9}$, or after 300 iterations.

On our data: 30–120 iterations, under a second. Checked against PyTorch's
L-BFGS on the same objective: 0 different answers out of 280, final loss
equal or lower.

### 6. Choosing the two knobs (cross-validation)

The learning pool $D$ (train + val) is split into folds $F_1 \dots F_5$. For
each $\lambda$, the judge $\theta_{-f}(\lambda)$ learns from $D \setminus F_f$ and
answers the examples of $F_f$; collecting the five folds gives every example
$e$ an **out-of-fold** answer $\hat P_e(\lambda, T)$ from a judge that never saw it.

$$
\lambda^\star = \arg\max_{\lambda \in \{10^{-4},\,10^{-3},\,10^{-2},\,0.03,\,0.1\}}
\ \frac{1}{K'} \sum_{c} \operatorname{recall}_c\!\left(\hat P(\lambda, 1)\right)
\quad\text{(then lower loss)}
$$

$$
T^\star = \arg\min_{T \in \{2,\,1.5,\,1,\,0.7,\,0.5,\,0.35,\,0.25,\,0.18,\,0.12,\,0.08,\,0.05\}}
\ -\frac{1}{|S|} \sum_{e \in S} \log \hat P_{e, y_e}(\lambda^\star, T)
$$

where $S$ is the scored part of the pool (examples labelled by a person:
implicit confirmations are the old judge's answers and would reward
over-confidence). Then the final judge learns from all of $D$ with
$\lambda^\star$. Cost: 25 small trainings — seconds, because the fingerprints
are already computed.

The first picks the brake that is right most often *per class* (so "always
the frequent class" cannot win); the second picks the temperature that makes
the percentages honest (it punishes both being too cautious and being sure
and wrong). The boxing judge's curve on the full dataset (5 frames, 1,444
pool videos from 14 evenings, folds of whole evenings):

![out-of-fold loss against T](docs/img/temperature.svg)

### 7. Reports and promotion

Calibration error (how far "x % sure" is from "right x % of the time"),
over 10 confidence bins $B$:

$$
\mathrm{ECE} = \sum_{B} \frac{|B|}{n} \,\left|\, \overline{\mathrm{conf}}(B) - \overline{\mathrm{acc}}(B) \,\right|
$$

A candidate judge replaces the active one only if, on a test set neither
has seen,

$$
\overline{\mathrm{recall}}_{\text{new}} > \overline{\mathrm{recall}}_{\text{old}}
\quad\text{and}\quad
\mathrm{recall}_{c,\text{new}} \ge \mathrm{recall}_{c,\text{old}} - 0.10
\ \ \text{for every class with} \ge 5 \text{ test examples}
$$

and the new-example trigger is
$n_{\text{new}} \ge \max(50,\ 0.2 \cdot n_{\text{dataset}})$, counted from
the last attempt.

---

## The lab notebook

Everything below was measured while the tool was being designed, on the
first real data: **352 short videos from three boxing evenings** (A: 72,
B: 209, C: 71), labelled by a person, 3 frames per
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
| L2 brake | best of {1e-4, 1e-3, 1e-2, 3e-2, 1e-1} by 5-fold cross-validation on train + val (mean per-class accuracy, then loss) |
| Temperature T | best of {2, 1.5, 1, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05} on the same out-of-fold answers (loss) |
| Folds | always 5. Every example has a group and there are ≥ 5 groups: whole groups packed into the folds (largest first, into the smallest fold; never split). Otherwise: stratified by class, fixed seed |
| Final judge | learns from train + val (85 %) with the chosen knobs; test (15 %) never learned from |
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

## What makes it work well

The judge is a single layer on top of fingerprints: it can only separate
classes whose fingerprints **sit in different places**. The eye puts images
that *mean* different things in different places, so the rule of thumb is
simple: **the more visibly distinct your classes are, the better the judge
does** — and no amount of training fixes two classes that look the same.

The boxing task shows both ends (out-of-fold recall, 14 evenings):

| Class | Recall | What it looks like |
|---|---:|---|
| fight | **96.2 %** | two boxers exchanging punches in the ring — unmistakable |
| verdict | 91.7 % | referee between the two boxers, an arm raised |
| audience | 85.3 % | rows of people facing the camera |
| entrance | 80.4 % | a boxer walking — close to "a boxer standing" |
| corner | 75.8 % | a boxer standing with the team — close to warm-up and entrance |
| other | **64.8 %** | "everything else" — see below |

### The trouble with "everything else"

`other` in the boxing task means backstage, changing rooms, warm-ups,
award ceremonies, a coach alone in the stands… It is defined **by exclusion**
("none of the above"), so it has no look of its own: its examples are
scattered all over the fingerprint space, next to every other class. That
shows in two ways:

- it has the **lowest recall** (64.8 %): a third of its videos are taken for
  something else;
- its mistakes go **everywhere** — out of 159 `other` videos, the judge said
  corner 19 times, entrance 13, verdict 13, audience 10. A warm-up with gloves
  on looks like a corner; a backstage corridor looks like an entrance.

The other classes are rarely taken for `other` (it receives few mistakes,
so its *precision* stays at 85 %): the judge has learnt that "other" is a
risky answer and gives it only when it is sure.

What helps, in order of effect:

1. **Split the catch-all when you can.** If "everything else" contains a few
   frequent, recognisable scenes (here: backstage warm-up, changing room,
   awards), give each its own class; keep a small `other` for the truly
   rare. Each new class needs its 20+ examples.
2. **Give it many and varied examples.** A catch-all needs more examples
   than a clear class, from as many groups as possible: every kind of
   "else" it should cover.
3. **Write down the border rules and apply them everywhere** (next section).
   Most confusions sit on borders people argue about too.
4. **Let the app's threshold catch the rest.** A catch-all's answers are
   less confident: at 60 % many of them go to a person instead of being
   wrong in silence.

### Rules for good classes

- **Visible in the images.** "A fight that ended by KO" is not a class the
  frames can show; "boxer on the floor" is.
- **One answer per example.** Classes must not overlap. If an example can
  honestly be two things, write which one wins (in the boxing rules: a
  mixed clip is what most of its frames show).
- **Same rules for every group.** A class that means one thing on Monday's
  data and another on Friday's teaches the judge noise.
- **Balanced enough.** Rare classes are weighted up automatically, but
  weighting cannot invent variety: 20 examples minimum per class, 50+
  recommended.

---

## Preparing your dataset

### 1. Collect and cut

Put the images of each example where the CSV can reach them, with paths
relative to the CSV file. Any layout works; one folder per example is the
easiest to check by eye:

```
my-dataset/
├── examples.csv
└── frames/
    ├── clip-0001/  f10.jpg  f30.jpg  f50.jpg  f70.jpg  f90.jpg
    ├── clip-0002/  f10.jpg  f30.jpg  f50.jpg  f70.jpg  f90.jpg
    └── …
```

- **Images**: anything Pillow opens (JPEG, PNG, WebP…), converted to RGB.
  Keep them moderately sized — the eye works at about 256 patches of
  16 × 16 pixels whatever you give it; 640 px on the long side is plenty.
  Images over 64 megapixels, or 128× taller than wide, are refused.
- **From a video**: take the frames at **fixed positions of its length**
  (the boxing task uses 10 / 30 / 50 / 70 / 90 %), always the same way —
  your app must cut the frames of new videos exactly as you cut the
  training ones. Avoid the very first and last frames (black, fades).
- **Same number of images per example** whenever you can. The task fixes
  the maximum when it is created; a shorter example is accepted and
  counted in the report.

### 2. Label

One row per example in `examples.csv`:

```csv
id,class,images,group
clip-0001,fight,frames/clip-0001/f10.jpg|frames/clip-0001/f30.jpg|frames/clip-0001/f50.jpg|frames/clip-0001/f70.jpg|frames/clip-0001/f90.jpg,evening-01
clip-0002,corner,frames/clip-0002/f10.jpg|frames/clip-0002/f30.jpg|frames/clip-0002/f50.jpg|frames/clip-0002/f70.jpg|frames/clip-0002/f90.jpg,evening-01
clip-0153,verdict,frames/clip-0153/f10.jpg|frames/clip-0153/f30.jpg|frames/clip-0153/f50.jpg|frames/clip-0153/f70.jpg|frames/clip-0153/f90.jpg,evening-02
```

- `id`: unique, any text without control characters (up to 200 chars).
  Keep it stable: it is how you later confirm or correct an example.
- `class`: exactly one of the task's class names.
- `images`: 1 to N paths separated by `|`.
- `group`: optional but **strongly recommended**. Examples of the same group
  are kept together when the judge is tested, so the scores measure what you
  care about: *a new evening, a new camera, a new batch*. With 5 or more
  groups, cross-validation uses whole groups; with fewer, it falls back to
  random folds and the scores come out a little optimistic.

**Write your labelling rules down** — a page with each class, what it
includes, what it does not, and how borderline cases are decided — and
apply them to every group. In the boxing task, writing the visual rules and
relabelling the 15 videos that broke them raised the mean per-class
accuracy on a held-out evening from 79.2 % to 82.7 % (corner: 75 % → 90 %),
with the same data otherwise.

### 3. Clean

- **Remove what is not an example of anything**: accidental recordings,
  black or frozen clips, test shots. Left in, they are labelled as some real
  class and teach the judge that class looks like nothing.
- **Remove duplicates across groups**: the same file delivered twice would
  sit on both sides of a test.
- **Check the counts** before training:

```bash
fast-classifier new my-task --classes fight,corner,entrance,verdict,audience,other --images-per-example 5
fast-classifier add my-task --csv my-dataset/examples.csv
fast-classifier counts my-task     # per class and part; flags a class under 20 (training refuses it), warns under 50
```

### 4. Train, then read the mistakes

```bash
fast-classifier train my-task      # judge v001 + test report + out-of-fold report
fast-classifier --json report my-task
```

The report's **out-of-fold mistakes** (in `judges/v001.json`, also in
`report --json`) are listed **most confident first**: each one is an example
that a judge which never saw it was sure belongs to another class. The top
of that list is where wrong labels hide:

```json
{"id": "clip-0412", "group": "evening-07", "label": "other", "answer": "corner",
 "confidence": 0.97, "label_probability": 0.01}
```

Look at the images: either the label is wrong (fix it in the CSV and `add`
again — a changed label counts as a new example for the next training), or
the rule between the two classes is unclear (write it down, apply it to all
groups). Repeat until the top of the list is made of honest borderline
cases. Then let the app collect confirmations, and let
[self-improvement](#5-self-improvement) take it from there.

---

## Using it

### Install

```bash
uv add "fast-classifier @ git+https://github.com/ArtiomIV/fast-classifier@v0.1.1"
# or: pip install "git+https://github.com/ArtiomIV/fast-classifier@v0.1.1"
# pulls onnxruntime, numpy, Pillow — never PyTorch. Not on PyPI (yet).
```

That is all: **the eye downloads by itself** the first time something needs
it (`Eye.open()`, `Task.open(...)`, any command that looks at images). It is
the official eye of this version — its URL and the SHA-256 of its files are
written in the package — fetched once from the
[v0.1.0 release](https://github.com/ArtiomIV/fast-classifier/releases/tag/v0.1.0)
(371 MB, resumable), checked, and from then on used without any network. A
file with any other content is refused.

```bash
fast-classifier eye download                # fetch it now (e.g. while installing), not at first use
fast-classifier eye check                   # re-verify every file with SHA-256
fast-classifier eye install <folder>        # or copy an eye from a folder (an offline PC)
fast-classifier eye download <url>          # or from another URL holding the three files
```

- **No network, ever:** set `FAST_CLASSIFIER_OFFLINE=1` (or call
  `Eye.open(download=False)`); a missing eye is then an `EyeError` that says
  what to run. An eye folder you pass yourself (`Eye.open(folder)`,
  `--eye <folder>`) is never downloaded.
- **Where it goes:** the user data folder (`%LOCALAPPDATA%\fast-classifier\eye`
  on Windows, `~/Library/Application Support/fast-classifier/eye` on macOS,
  `~/.local/share/fast-classifier/eye` on Linux); override with
  `FAST_CLASSIFIER_HOME`.
- **An app** can show its own progress bar:
  `ensure_eye(progress=lambda name, done, total: ...)` (bytes; total 0 = unknown).
  Without one, a single warning line is logged when the download starts.
- To build the eye yourself from Google's weights instead, see
  [Development](#development).

### Set up a task (once)

```bash
fast-classifier new my-task --classes fight,entrance,verdict,audience,other --images-per-example 3
fast-classifier add my-task --csv examples.csv
fast-classifier counts my-task        # examples per class and part, errors and warnings
fast-classifier train my-task         # judge v001 + the full test report
```

`examples.csv` has one row per example; image paths are separated by `|` and
relative to the CSV; `group` is optional:

```
id,class,images,group
video-001,fight,frames/001a.jpg|frames/001b.jpg|frames/001c.jpg,evening-1
video-002,verdict,frames/002a.jpg|frames/002b.jpg|frames/002c.jpg,evening-1
```

### Use it in an app (Python)

```python
from fast_classifier import Task

task = Task.open("my-task", on_event=print)  # on_event is optional: it gets every decision

# an item arrives: probabilities, immediately (its fingerprints wait for a confirmation)
probs = task.classify(["a.jpg", "b.jpg", "c.jpg"], id="video-123")
# -> {"fight": 0.81, "entrance": 0.03, "verdict": 0.12, "audience": 0.02, "other": 0.02}
# what to do with 0.81, and below which value to ask a person, is the app's decision

# a person confirmed it, or changed it
task.confirm("video-123", "verdict")  # explicit; a class different from the judge's = correction
task.confirm("video-124", "fight", kind="implicit")  # left unchanged after working on it

# at a quiet moment (e.g. the end of a working session)
if task.ready():
    outcome = task.improve()  # {"outcome": "promoted" | "discarded", "reason": ..., ...}
```

`classify` may be called from several threads while another one confirms or
improves: the active judge switches atomically. Every expected failure raises
a subclass of `FastClassifierError` (`ImageError`, `EyeError`,
`DatasetError`, `TaskError`, `NotTrainedError`).

### From the command line

```bash
fast-classifier classify my-task a.jpg b.jpg c.jpg --id video-123   # add --json for machines
fast-classifier confirm my-task video-123 verdict                   # or --implicit
fast-classifier status my-task          # new examples, threshold, ready?
fast-classifier improve my-task         # --force to retrain below the threshold
fast-classifier versions my-task        # every judge, the active one starred
fast-classifier activate my-task v002   # roll back / forward
fast-classifier report my-task          # test report of the active judge + its out-of-fold report and mistakes
fast-classifier --threads 7 add my-task --csv more.csv   # fewer CPU threads: the computer stays usable
```

**Fingerprint memory.** Every fingerprint the eye computes is remembered,
keyed by the SHA-256 of the image's content (not its path), in one small
SQLite file per eye and per version of the image preparation, in the user
data folder (~3 KB per image; never the image). An image seen before — in
another task, a reloaded CSV, a second training — costs nothing.
`tools/seed_cache_from_task.py` fills the memory from an existing task;
`--no-cache` (or `Eye.open(cache=False)`) turns it off.

**CPU threads.** By default the eye uses every physical core: fastest, but
the computer is busy. `--threads N` (or `Eye.open(threads=N)`) limits it —
about half the cores keeps it usable. Run one heavy job at a time: two
processes that both want every core are slower together than one after the
other.

---

## How we tested it

Four layers, from the smallest to the whole:

| Layer | What | Result |
|---|---|---|
| **Unit and integration tests** (87, `uv run pytest`) | preparation (grid sizes, patch order, refusals), eye files (SHA-256, damage, install, resumable download incl. a server returning 206/416, progress), the official eye (every file pinned, a swapped file refused, downloaded once then never again, offline switch, a given folder never downloaded, the manifest and the identity pinned too), judge (class weights, **gradient vs finite differences**, L-BFGS on a quadratic, determinism, L2 effect, T effect, save/load without pickle), store (70/15/15 per class, implicit never in test, permanent parts, 8 threads writing), cross-validation folds (stratified, deterministic; whole groups never split, 5 balanced folds even with 300 groups) and knob choice, out-of-fold report and mistakes list, fingerprint memory (content keys, computed once, per eye), metrics and the promotion rule, the whole task flow (train, classify, confirm, correction, silence ≠ label, threshold counting, tie keeps the old judge, promotion and rollback, classify while improving), CLI end to end | all green; synthetic images only, real-eye tests opt-in |
| **Factory checks** (`tools/build_eye.py`, refuses to write a failing eye) | positions on 1,211 grids · preparation vs transformers on 11 image shapes · network vs transformers · ONNX Runtime vs PyTorch at batch 1/2/5/16 | ≤ 1.9e-6 · ≤ 1.2e-7 · ≤ 3.1e-6 · ≤ 3.1e-6 |
| **Gates against the lab** (local data) | `check_eye_vs_lab.py`: package fingerprints vs the lab's · `check_judge_vs_torch.py`: numpy judge vs PyTorch judge | identical (0.0) on 352 videos, PyTorch never loaded · 0 of 280 answers different, loss equal or lower |
| **End-to-end as a client** (`lab_end_to_end.py`) | CSV → new → add → train → classify / confirm → improve, on 352 real videos | below |
| **The full dataset** | `new` → `add` → `train` on 1,698 real videos from 14 evenings, 6 classes, 5 frames; out-of-fold on whole evenings; one evening held out for a blind check; `improve` on top | [below](#results-on-the-full-dataset) |

---

## Results on the full dataset

The task the tool was built for, at its current size: **1,698 short phone
videos from 14 boxing evenings** (2024 → 2026), labelled by hand with the
same visual rules everywhere, **6 classes**, **5 frames** per video (at
10 / 30 / 50 / 70 / 90 % of its length). Accidental recordings (black,
still, unreadable) were taken out of the dataset first (4 videos). The
evenings are numbered in date order; their names stay private.

| Class | Videos | | Split (tool's own, fixed) | Videos |
|---|---:|---|---|---:|
| fight | 951 | | training | 1,189 |
| other | 187 | | validation | 255 |
| entrance | 180 | | test | 254 |
| corner | 155 | | **learning pool** (training + validation) | **1,444** |
| verdict | 113 | | | |
| audience | 112 | | | |

**Headline numbers** (knobs chosen by cross-validation on whole evenings:
`L2 = 1e-4`, `T = 0.35`):

| | Videos | Accuracy | Mean per-class accuracy | At 60 %: decided right / wrong / to a person |
|---|---:|---:|---:|---|
| **Test** (the tool's split) | 254 | **92.5 %** | **89.2 %** | 210 / **7** / 37 |
| **Out-of-fold** (every evening answered by a judge that never saw it) | 1,444 | **88.2 %** | **82.3 %** | 1,121 / **62** / 261 |
| **Blind evening** (judge trained on the other 13 evenings) | 131 | 79.4 % | 82.7 % | 81 / **7** / 43 |

The out-of-fold row is the honest estimate for **a brand-new evening**: it is
what the judge does on evenings it has never seen, and it is lower than the
test row because test videos come from evenings the judge already knows.
The blind evening is the hardest one of the 14 (a lot of backstage footage);
its labels were reviewed once more after an earlier check, so that row is
slightly optimistic (131 videos: measured before 3 accidental recordings of
that evening were removed from the dataset).

### Evening by evening

![out-of-fold accuracy per evening](docs/img/evenings.svg)

Thirteen evenings out of fourteen land between 83 % and 97 %. The weak one
(evening 9) is the blind evening above: mostly warm-ups and changing-room
footage, which the judge sometimes takes for a corner.

### Per class

| Class | Test recall | Test precision | Out-of-fold recall | Out-of-fold precision |
|---|---:|---:|---:|---:|
| fight | 97.2 % | 98.6 % | 96.2 % | 98.2 % |
| corner | 82.6 % | 73.1 % | 75.8 % | 69.9 % |
| entrance | 81.5 % | 84.6 % | 80.4 % | 73.2 % |
| verdict | 100 % | 81.0 % | 91.7 % | 75.2 % |
| audience | 88.2 % | 100 % | 85.3 % | 78.6 % |
| other | 85.7 % | 92.3 % | 64.8 % | 85.1 % |

The frequent, visually clear class (fight) is almost always right. The
hard pairs are the ones a person also argues about: a boxer standing with
the team (corner) vs warming up backstage (other), or waiting at the tunnel
exit (entrance). Out-of-fold confusion matrix (rows = true, columns =
answer):

| | fight | corner | entrance | verdict | audience | other |
|---|---:|---:|---:|---:|---:|---:|
| **fight** | **778** | 8 | 11 | 8 | 3 | 1 |
| **corner** | 5 | **100** | 11 | 5 | 4 | 7 |
| **entrance** | 6 | 10 | **123** | 2 | 4 | 8 |
| **verdict** | 1 | 1 | 5 | **88** | 1 | 0 |
| **audience** | 1 | 5 | 5 | 1 | **81** | 2 |
| **other** | 1 | 19 | 13 | 13 | 10 | **103** |

### What a threshold buys

The tool returns probabilities and never decides; the app that uses it sets
a threshold under which a person looks. The report's
*"if you used threshold X"* table, out-of-fold:

![decided right, decided wrong, left to a person at each threshold](docs/img/thresholds.svg)

At 60 %, 82 % of the videos are sorted with nobody looking (78 % right,
4.3 % wrong without a warning); at 80 %, the silent mistakes drop to 1.2 %
but 42 % of the videos go to a person.

### Time

On the laptop of the notebook (i9-12900H, no GPU): the eye takes about
0.6 s per video at 5 frames, computed once per frame and remembered.
A first training on the 1,698 videos (25 cross-validation fits + the final
one + both reports) takes about a minute; an `improve()` on the same pool
about 15 s, without loading the eye (the examples keep their fingerprints).

### The self-improvement loop at this size

The retraining trigger is $\max(50,\ 0.2 \cdot n)$ new examples: with 1,698
examples, **340** confirmed or corrected videos. A forced `improve()` with
nothing new produced a candidate with the same test score, and the
promotion rule kept the old judge (*"not better: 89.2 % → 89.2 %"*): a
retraining never replaces a judge with one that is merely equal.

---

## End-to-end on real data

The 352 boxing videos of the notebook (evenings A, B, C), put through the
tool exactly as a client would: CSV → `new` → `add` → `train` → `classify` /
`confirm` → `improve`. Test sets come from the tool's own 70/15/15 split, so
the numbers are not those of the notebook (which held out whole evenings).
The "at 60 %" column applies the host app's rule only to read the report.

| Run | Test examples | Accuracy | Mean per-class accuracy | At 60 %: decided / wrong / to a person |
|---|---|---|---|---|
| **1. All 352 videos** (the boxing judge, 3 frames) | 51 | 92.2 % | 91.4 % | 46 / **1** / 5 |
| **1b. All 352 videos, 5 frames** | 51 | **94.1 %** | **92.0 %** | 45 / **0** / 6 |
| **2a. First judge**: evenings A + B (+ the 6 verdicts of C) | 42 | 85.7 % | 76.8 % | 33 / 3 / 9 |
| **2b. After the other 65 videos of C were classified and confirmed** | 51 | 92.2 % | 87.4 % | — |

Method version 2 (knobs by cross-validation). With version 1 (knobs on a
single 15 % validation part) the same runs gave 88.7 % (1), 67.8 % with
T = 0.05 and 6 confident mistakes (2a) and 86.8 % (2b): the single small
validation part chose badly in 2 trainings out of 4.

In run 2 the 65 arriving videos were classified one by one; the true answer
confirmed 54 and corrected 11. `ready()` said yes (65 new ≥ 58) and
`improve()` **promoted** the new judge: mean per-class accuracy
**78.8 % → 87.4 %** on a test set neither judge had seen. Computing the
fingerprints of 352 videos takes 2–8 minutes once (that is the eye, 3 or 5
frames); with the fingerprint memory, run 1b only computed the 2 new frames
per video: 155 s on 7 threads. A training (25 cross-validation fits + the
final one) takes 10–20 s.

What the run taught us:

- **The minimum per class works.** Evenings A + B alone have 18 verdicts:
  the tool refused to train (minimum 20). That is why run 2 borrowed the 6
  verdicts of evening C.
- **Small validation sets make the knobs noisy — cross-validation fixes it.**
  With one validation part of 44 examples the first judge of run 2 chose
  T = 0.05 (6 confident mistakes at 60 %); choosing on out-of-fold answers of
  all 245 pool examples gives T = 0.25 and 3.
- **Folds drawn from the same evenings are a little optimistic.** When the
  pool holds only one or two evenings, random folds test the judge on videos
  from evenings it already knows, so T comes out a bit too sure for a new
  evening (whole-evening test below: 5 confident mistakes out of 65 decided).
  With ≥ 5 evenings the tool packs whole evenings into the folds, which
  measures exactly the new-evening case.
- **Small test sets guard little.** A class needs ≥ 5 test examples to be
  protected by the promotion rule; with ~3 verdicts in test, rare classes are
  not guarded until the dataset grows.

### 3 frames or 5?

The same 352 videos with 2 more frames each (at 30 % and 70 % of the
length), same split. At 60 %: decided / wrong / to a person.

| Comparison (knobs by cross-validation) | 3 frames | 5 frames |
|---|---|---|
| tool's split, test 51 | 47/51 · 46 / 1 / 5 · at 70 %: 36 / 0 / 15 | **48/51** · 45 / **0** / 6 · at 70 %: **44 / 0 / 7** |
| whole evenings, A → B (209) | 193 · 181 / 5 / 28 | **194** · **184** / 5 / 25 |
| whole evenings, A + B → C (71) | 62 · 58 / 2 / 13 | **63** · **65** / 5 / 6 |
| eye time per video | 0.29 s | 0.62 s |

5 frames are right a little more often (one more answer per test) and more
decided without a person, at twice the eye time. On a brand-new evening the
extra confidence also brings a few more confident mistakes (A + B → C: 5 vs
2), the optimism of same-evening folds described above. With the version-1
method the 5-frame judge had looked worse (45/51): that was the knob choice,
not the frames.

---

## Limits (read before using)

- It recognises **what kind of scene** an image shows. It does not count,
  read text, find tiny details, or understand **motion** (images are judged
  one by one).
- **It needs examples.** ~20 per class minimum; more and more varied is
  better. There is no zero-shot mode.
- **It is only as good as the classes are distinct.** Classes that look the
  same, or a catch-all "everything else", stay weaker however long you
  train: see [What makes it work well](#what-makes-it-work-well).
- Measured on one domain (boxing evenings, vertical phone video). For another
  task, trust your own test report, not ours.
- Images 128× taller than wide (or more) are rejected.
- An example has at most N images (N fixed when the task is created); fewer is allowed.
- With small datasets (a few dozen validation or test examples) the chosen
  temperature and the promotion guard are noisy: see the end-to-end run.

---

## Development

```bash
uv sync                                   # dev tools; run-time deps only, no PyTorch
uv run pytest                             # 87 tests, synthetic images only, no network
FAST_CLASSIFIER_TEST_EYE=<eye folder> uv run pytest   # + tests on the real eye
uv run ruff check . && uv run ruff format --check . && uv run mypy fast_classifier

uv sync --group factory                   # PyTorch & co, only to build the eye
HF_HUB_OFFLINE=1 uv run python tools/build_eye.py models/eye

# remove build metadata from an existing eye, keeping its identity
uv run --no-project --with onnx==1.23.2 --with-editable . python tools/clean_eye.py models/eye models/eye-clean --images <frames>
```

**Build metadata.** PyTorch's ONNX export writes, for every node, the Python
stack trace that produced it — with the absolute paths of the computer that
built it. ONNX Runtime never reads them, and they do not belong in a public
file. `build_eye.py` removes them before the checks. `tools/clean_eye.py`
removes them from an eye built before that, and refuses to write the result
if any path is left, if the graph changed beyond its metadata, or if a
single fingerprint differs by a single bit on the test images (12 synthetic
shapes + a folder of real frames). Because the network is the same, the clean
manifest keeps the old eye's `eye_id`: every task, judge and fingerprint
memory made with it keeps working. The official v0.1.0 eye is such an eye:
the one every number in this README was measured with (`1ad06001…`), cleaned
(3,202 metadata entries removed; identical fingerprints on 672 images).

`tools/build_eye.py` refuses to write an eye unless every check passes:
positions equal to PyTorch's on 1,211 grids (≤ 2e-6), preparation equal to
transformers (≤ 2e-7), network equal to transformers (≤ 4e-6), ONNX Runtime
equal to PyTorch at batch sizes 1, 2, 5 and 16 (≤ 4e-6). Two more tools check
the package against the lab on local data (never in this repository):
`check_eye_vs_lab.py` (fingerprints: identical on 352 videos, PyTorch never
loaded) and `check_judge_vs_torch.py` (numpy judge vs PyTorch: 0 of 280
answers different, final loss equal or lower). `lab_end_to_end.py` is the
run above.

---

## Roadmap

| Step | | |
|---|---|---|
| A.1 | project skeleton (uv, ruff, mypy strict, pytest, gitleaks) | ✅ |
| A.2 | eye factory (dev only): SigLIP 2 → ONNX + position matrices + checks + manifest | ✅ |
| A.3 | eye at run time: install / download + SHA-256, images → fingerprints, no PyTorch | ✅ |
| A.4 | datasets: CSV input, checks, fingerprint store, permanent split | ✅ |
| A.5 | judge training in numpy (same answers as the PyTorch reference) | ✅ |
| A.6 | test report, incl. the "if you chose threshold X" table | ✅ |
| A.7 | classify: images → probabilities | ✅ |
| A.8 | self-improvement loop, versions, rollback, thread safety | ✅ |
| A.9 | Python library + command line | ✅ |
| A.10 | tests (synthetic images only — no real frames in this repository) | ✅ |
| A.11 | documentation | ✅ |
| A.12 | end-to-end check on the 352 videos, as a user would | ✅ |
| A.12b | the full dataset: 1,698 videos, 14 evenings, 6 classes, 5 frames; one evening held out | ✅ |
| — | knobs by cross-validation: always 5 folds of whole groups, out-of-fold report, mistakes list (method version 3) | ✅ |
| — | fingerprint memory (content-keyed, per eye) and `--threads` | ✅ |
| — | MIT licence, public repository | ✅ |
| — | first app using it: a boxing-video review app, tested on real evenings (its judge lives in a separate repository, not here) | ✅ |
| A.13 | release 0.1.0: the eye attached (build metadata removed, same fingerprints), downloaded by itself and pinned by SHA-256, typed package (`py.typed`) | ✅ |
| — | 0.1.1: the eye-cleaning tool looks for generic path words, never a computer's names (same eye as 0.1.0) | ✅ |
| next | continuous integration on Windows and Linux (macOS to decide) | to do |
| next | PyPI package | to decide |

---

## Credits and licences

- **SigLIP 2** — Google, *SigLIP 2: Multilingual Vision-Language Encoders with
  Improved Semantic Understanding, Localization, and Dense Features* (2025);
  weights `google/siglip2-base-patch16-naflex`, Apache License 2.0. The eye
  file distributed by this project is a conversion of those weights.
- **ONNX Runtime** — Microsoft, MIT License.
- **"Language Models Can Rewrite Their Own Weights"** — arXiv 2611.21885, the
  method reproduced in step 2 of the notebook.
- This repository's own licence: [MIT](LICENSE). The eye's weights keep their
  own licence (Apache 2.0, above).
