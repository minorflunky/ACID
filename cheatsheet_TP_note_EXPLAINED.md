# ACID — TP noté Cheatsheet, Explained Simply

A plain-language companion to `cheatsheet_TP_note.ipynb`. No jargon assumed,
analogies everywhere. Read top to bottom; each section stands alone.

**The whole thing in one breath:** look at your data and split it → scale if the
model cares about distances → pick a model → train it → score it with the right
metric → validate properly and never leak the test data.

---

## §0. Setup (the imports)

Imagine you're cooking. Before you cook, you lay out your tools on the counter:
knife, pan, salt.

That's all this section is. Python doesn't know about math, tables, or plotting
by default, so we "import" libraries — pre-written toolboxes:

- **numpy** — fast math on lists of numbers.
- **pandas** — works with tables (like Excel inside Python).
- **matplotlib** — draws graphs.
- **scikit-learn (sklearn)** — the machine-learning toolbox: ready-made models,
  metrics, data splitters.
- `np.set_printoptions(...)` — cosmetic: makes numbers print readably (not 15
  decimals).

Put this at the top of every notebook, run it once, and all the tools become
available. Forget it and nothing else works.

---

## §1. Data handling & preprocessing

**"Data" = a table.** Rows are examples (one fish, one flower, one patient).
Columns are measurements about each example (width, height, color...).

Vocabulary:
- **Features (X)** — the input columns you learn *from*.
- **Target / label (y)** — the answer column you want to predict. Supervised
  learning has it; unsupervised doesn't.

### Look at your data first
- `shape` — how many rows/columns.
- `head()` — show the first rows.
- `describe()` — averages, min, max per column.
- `value_counts()` — count per category.

Why? The #1 cause of dumb results is bad data (missing values, wrong types,
weird scales).

### Splitting: train vs test
**You must test your model on data it has never seen.** If you teach with all
the data and test on the same data, the model just memorizes — like handing
students the exact exam questions in advance. Of course they'd score 100%, but
they learned nothing.

- **Training set** (~75%) — the model studies this.
- **Test set** (~25%) — the "real exam," used only at the very end.

`train_test_split` cuts the data. Two options that matter:
- `random_state=42` — the same split every run (reproducibility). Otherwise you
  can't compare experiments.
- `stratify=y` — keeps class *proportions* equal in both sets. If 10% of your
  data is "cat", both sets will be ~10% cat. Crucial when classes are
  unbalanced.

### Standardization (scaling)
Different columns have different units. Comparing people by **height in mm**
(1750) and **weight in tonnes** (0.07): a model that measures "distance" will
let height drown out weight, even though both matter.

**Standardization** fixes this: for each column, subtract its average and
divide by its spread (standard deviation). Now every column is centered around 0
with a similar size — apples to apples.

> **Golden rule:** fit the scaler **on the training set only**, then apply the
> *same* transformation to the test set. Using test statistics is **leakage**
> (cheating by peeking at the exam).

---

## §2. Metrics

A **metric** is a number saying *how good* your predictions are.

### §2.1 Classification metrics
Classification = predicting a **category** (spam / not spam).

The **confusion matrix** — a 2×2 scoreboard for yes/no:

```
                 predicted "no"   predicted "yes"
actual "no"          TN               FP
actual "yes"         FN               TP
```

- **TN** truly no, said no ✅
- **TP** truly yes, said yes ✅
- **FP** said yes, actually no ❌ (false alarm)
- **FN** said no, actually yes ❌ (miss)

From the scoreboard:
- **Accuracy** = (TP+TN)/everything — "fraction correct." Lies when classes are
  unbalanced: if 99% of emails are not spam, "always not spam" is 99% accurate
  and useless.
- **Precision** = TP/(TP+FP) — "when I say yes, how often am I right?" Few false
  alarms.
- **Recall** = TP/(TP+FN) — "of the real yeses, how many did I catch?" Few misses.
- **F1** = balance of precision and recall (harmonic mean). Use when you care
  about both.

**When to care about what:**
- Cancer screening → prefer false alarms over misses → **recall**.
- Spam filter → prefer letting spam through over deleting real mail →
  **precision**.
- **Imbalanced data** → never trust accuracy alone; look at precision/recall/F1.
- **Multiclass** → average the metrics: `macro` (every class equal) or
  `weighted` (by how common each class is).

### §2.2 Regression metrics
Regression = predicting a **number** (price, temperature).

- **MSE** — average of (error)². Squaring punishes big misses hard. Units are
  squared, so hard to read directly.
- **RMSE** — square root of MSE. Same units as the target → easy to interpret
  ("off by ~$5 on average").
- **MAE** — average of |error|. Simply "how far off, on average"; more forgiving
  of a few huge mistakes.
- **R²** — "what fraction of the target's ups and downs did I explain?" 1 =
  perfect, 0 = no better than always guessing the average, negative = worse than
  guessing the average.

Rough guide: **RMSE/MSE** to punish big errors, **MAE** with outliers, **R²** to
describe overall explanatory power.

---

## §3. Linear regression

The simplest predictor: **draw the best straight line through your data.**

Model: `ŷ = w·x + b`.
- `w` = **slope** ("for +1 in x, y changes by w").
- `b` = **intercept** ("where the line crosses the y-axis").

"Best" line = the one minimizing the total squared vertical distance between
points and the line (**Ordinary Least Squares**).

Two ways to get it:
1. **Normal equation** — a formula: `w = (XᵀX)⁻¹ Xᵀy`. One-shot matrix algebra.
   In code we use `np.linalg.solve`, which is safer than literally inverting.
2. **scikit-learn** — `LinearRegression().fit(X, y)`; `.coef_` = slope(s),
   `.intercept_` = `b`.

**Multiple** linear regression = several inputs: `ŷ = w₁x₁ + w₂x₂ + ... + b`.
One slope per feature.

Why not always use the formula? With *millions* of features, `(XᵀX)⁻¹` is
expensive or unstable — that's where gradient descent (§4) comes in.

---

## §4. Gradient descent

Finding the best line **by taking small steps downhill**, instead of a formula.

**Analogy:** you're on a hilly landscape in thick fog, wanting the lowest point.
Feel the **slope under your feet** and step **downhill**. Repeat until flat.

- "Landscape height" = your **loss** (how wrong the model is). Lower = better.
- **Gradient** = the slope (uphill direction). You step the *opposite* way.
- **Learning rate (η)** = step size.

Update rule: `w ← w − η · gradient`.

**Learning rate:**
- Too small → crawl, takes forever.
- Too big → overshoot, bounce, or blow up (`NaN`).
- Just right → steady descent to the minimum.

**Two practical musts:**
1. **Standardize features first.** A huge feature next to a tiny one makes a long
   skinny valley, and gradient descent zig-zags horribly.
2. **Watch the loss.** Smoothly decreasing and flattening = good. Going up =
   learning rate too big.

For linear regression, gradient descent reaches the *same* answer as the normal
equation — it just gets there iteratively.

---

## §5. k-Nearest Neighbors (k-NN)

The laziest model — almost no work when "learning."

**Analogy:** you move to a new town and want to guess your neighbor's politics.
Look at the **k nearest houses** and go with the majority.

- **Training** = just memorize the data. That's it.
- **Predicting** = find the `k` closest training points and take a **majority
  vote**.

Details:
- **Distance** is usually Euclidean: `√(Δx₁² + Δx₂² + ...)`.
- **Scaling is critical** (big-unit features dominate the distance) → standardize.
- **`k` is your knob:**
  - Small `k` (e.g. 1) → jittery, follows noise → **overfits**.
  - Large `k` → too smooth, blurs boundaries → **underfits**.
  - Choose `k` by **cross-validation**; use an **odd** `k` to avoid ties.
- Can draw **non-linear** boundaries — its superpower.

Downside: slow predictions (compares to *every* training point each time).

---

## §6. Naive Bayes

A classifier based on **probability** and **Bayes' theorem**.

**Bayes in plain words:** start with a prior belief, see evidence, update.

Example — "Is this email spam?"
- **Prior:** 30% of emails are spam.
- **Evidence:** contains "lottery."
- **Update:** revise the probability using how often "lottery" appears in spam
  vs normal mail.

Math: `P(class | data) ∝ P(class) × P(data | class)`; predict the class with the
highest value.

**Why "naive"?** It pretends all features are **independent** — usually false
("width" and "area" are obviously related). A lie, but it works surprisingly
often.

**GaussianNB** (for numeric features) assumes each feature is a **bell curve**
within each class. "Training" = just compute the **average and spread of each
feature per class**. Blazing fast, no iteration.

Good to know:
- Very fast, works with little data, many classes.
- **Scaling doesn't change its predictions** (it treats each feature separately).
- Flaws: the independence lie; struggles with strongly correlated features.

---

## §7. PCA (ACP) — Principal Component Analysis

**Compress** many features into fewer while keeping the important information.

**Analogy:** photograph a 3D sculpture from many angles. Some angles show a lot
(the profile), some nothing (from the top it's a dot). PCA finds the **most
informative angles** so 1–2 photos describe the sculpture.

Steps:
1. **Center** the data (subtract the mean); **standardize** if units differ.
2. Compute the **covariance matrix** — "do columns move together?"
3. Find its **eigenvectors** (special directions) and **eigenvalues** (spread in
   each direction).
4. Sort directions by spread; keep the top `d`.
5. **Project** the data onto those `d` directions → fewer features.

**Explained variance ratio** = fraction of total spread captured by a direction.
Add them up and stop at a target (e.g. 80%).

Remember:
- PCA needs **centering** (`np.cov` centers internally — a common surprise).
- New axes are **uncorrelated** and perpendicular.
- **Keeping lots of variance ≠ keeping class separation.** The useful
  difference between classes may live in a low-variance direction PCA drops.
  Always check the classification score.
- `PCA(n_components=d)` does the math for you.

---

## §8. K-means (clustering)

The go-to **grouping** algorithm with **no labels** — discover groups of similar
points.

**Analogy:** scatter 500 people on a field; place `k` flagpoles so everyone is
close to *a* flag.

Algorithm:
1. Pick `k` starting centers (smart picking = **k-means++**).
2. **Assign** each point to the nearest center.
3. **Move** each center to the average of its points.
4. **Repeat** until nothing moves.

It minimizes **inertia** = sum of squared distances from points to their center.

**The catch:** you must **choose `k` yourself**. Two tricks:
- **Elbow method:** plot inertia vs `k`; look for the bend.
- **Silhouette score:** -1 to 1, higher = better separated.

Gotchas:
- **Scale features** first (big-unit features dominate distance).
- Only finds **round, similar-sized blobs**. Fails on interleaved crescents
  ("moons") — it slices them with a straight-ish boundary.
- **No noise option:** every point is assigned, even outliers.
- Different starts → different answers (local optima). sklearn runs it several
  times (`n_init`) and keeps the best.

Weird shapes or outliers? Use **DBSCAN** instead.

---

## §9. Cross-validation

A more trustworthy performance measure than a single split.

**Problem with one split:** your score might be lucky or unlucky depending on
which points landed in the test set.

**k-fold cross-validation:**
1. Chop data into `k` equal parts (folds), say 5.
2. Train on 4 folds, test on the 5th; record the score.
3. Repeat 5 times, each with a *different* test fold.
4. **Average** the 5 scores.

Now the estimate is stable, and the variation tells you if the model is
consistent.

**Why pipelines matter:** standardizing *outside* the folds leaks information
and gives falsely optimistic scores. A **`Pipeline`** bundles "scale → train"
so scaling happens *inside* each fold automatically. Safe and clean.

---

## §10. Cheat table

Just a lookup table. When you forget "what's the object for X," scan this
instead of hunting the notebook. Two columns matter: **object** (what to call)
and **key attribute** (how to read the result), plus a **pitfall list** — the
7–9 mistakes that cost the most marks.

---

## §11. Decision guides

The "which tool?" flowchart section. Turn exam questions into reflexes:

- **§11.1** — Labels? → supervised (regression/classification) vs unsupervised
  (PCA/K-means).
- **§11.2** — Which metric? → balanced vs imbalanced; regression vs
  classification.
- **§11.3** — Scale? → yes for distance/variance models (k-NN, K-means, PCA,
  gradient descent); irrelevant for Naive Bayes/trees.
- **§11.4** — Use PCA, how many components? → center/scale, fit on train, pick
  `d` by elbow or cumulative variance.
- **§11.5** — Hyperparameters? → mostly via cross-validation; per-knob advice.
- **§11.6** — K-means vs DBSCAN vs CAH? → cluster shape, do you know `k`, is
  there noise.
- **§11.7** — Validation checklist → leakage mistakes to avoid.
- **§11.8** — From scratch vs scikit-learn → formula next to library call.

---

## The whole thing in one breath

1. **Look at your data** and **split** it (train/test, stratified).
2. **Scale** if your model cares about distances.
3. **Pick a model:** line → regression; neighbors → k-NN; probabilities → Naive
   Bayes; compress → PCA; group → K-means.
4. **Train** (closed-form like regression, or step-by-step like gradient
   descent).
5. **Score** with the right metric.
6. **Validate** with cross-validation, and **never leak** the test data.

Everything else is details hanging off those six steps.
