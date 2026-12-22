# DBSCAN: training, scoring, validation and explanation

The theory behind [`index.html`](index.html), an interactive page for exploring how DBSCAN is fitted, applied to new data, evaluated, tuned and explained.

Sections 1 to 8 follow the page. Section 9 lists the exact settings used, and section 10 gives the default results so you can check that the page works as expected.

## Contents

1. [What training means without labels](#1-what-training-means-without-labels)
2. [How DBSCAN trains](#2-how-dbscan-trains)
3. [Scoring new points](#3-scoring-new-points)
4. [Measuring cluster quality](#4-measuring-cluster-quality)
5. [Choosing the parameters](#5-choosing-the-parameters)
6. [Prediction strength](#6-prediction-strength)
7. [Explaining clusters with SHAP](#7-explaining-clusters-with-shap)
8. [Common mistakes](#8-common-mistakes)
9. [Implementation details](#9-implementation-details)
10. [Default results](#10-default-results)
11. [References](#11-references)

## Notation

| Symbol | Meaning |
|---|---|
| $X$ | The dataset, with $n$ points $x_1, \dots, x_n$ and $p$ features |
| $d(a, b)$ | Euclidean distance between $a$ and $b$ |
| $\varepsilon$ | The `eps` parameter: the neighbourhood radius |
| $m$ | The `min_samples` parameter: the density threshold |
| $N_\varepsilon(x)$ | The points within $\varepsilon$ of $x$, including $x$ itself |
| $C_k$ | The set of points in cluster $k$ |
| $\ell(x)$ | The label of $x$, with $-1$ for noise |

---

## 1. What training means without labels

In supervised learning, training minimises the error between predictions and known labels. In unsupervised learning there are no labels, so training means finding structure in the data, and the algorithm defines what counts as structure.

"Scoring" can then mean two different things:

- **Assigning** new points to the structure already found (section 3).
- **Evaluating** how good that structure is (sections 4 and 6).

K-means and DBSCAN use different definitions of a cluster.

**K-means** optimises an explicit objective. For a chosen $k$, it looks for centroids $\mu_1, \dots, \mu_k$ that minimise the within-cluster sum of squares:

```math
\min_{C_1, \dots, C_k} \; \sum_{j=1}^{k} \sum_{x \in C_j} \lVert x - \mu_j \rVert^2
```

The fitted model is the set of centroids. Because each point goes to its nearest centroid, the clusters are always convex regions with straight boundaries.

**DBSCAN** has no objective function. It defines a cluster as a connected region of high density and runs a fixed procedure to find such regions. Clusters can have any shape, the number of clusters is an output, and points in sparse regions are left out as noise.

## 2. How DBSCAN trains

### Definitions

- **Core point:** $x$ is core if $|N_\varepsilon(x)| \ge m$. The count includes $x$ itself, as in scikit-learn.
- **Directly density-reachable:** $y$ is directly reachable from $x$ if $x$ is core and $y \in N_\varepsilon(x)$.
- **Density-reachable:** $y$ is reachable from $x$ if a chain of directly reachable steps leads from $x$ to $y$. Every point in the chain, except possibly $y$, must be core.
- **Density-connected:** two points are connected if both are reachable from the same core point.
- **Cluster:** a maximal set of density-connected points.
- **Border point:** a point that is not core but lies within $\varepsilon$ of a core point.
- **Noise:** a point that is neither core nor border.

### Procedure

The page shows training as four phases.

1. **Count neighbours.** Compute $|N_\varepsilon(x_i)|$ for every point and mark the core points.
2. **Link core points.** Build a graph that joins core points within $\varepsilon$ of each other. Each connected component is a cluster.
3. **Attach border points.** Give each border point the label of a core point within $\varepsilon$. A border point never extends a cluster.
4. **Label the rest noise.**

Common implementations interleave phases 2 and 3 while they expand each cluster. Separating them gives the same labels and is easier to follow.

### Properties

- **The fitted model is the set of labelled core points.** There are no weights or centroids.
- **Core and noise points do not depend on row order.** Neither does the grouping of core points.
- **Border points can depend on row order.** If a border point is within $\varepsilon$ of core points from two clusters, it goes to whichever cluster reaches it first.
- **Cluster IDs are arbitrary.** Clusters are numbered in order of discovery, so the same cluster can have a different number in another run.
- **Cost:** computing all pairwise distances takes $O(n^2)$ time. A spatial index can reduce this in low dimensions, but helps less as dimensions increase or if $\varepsilon$ is large.

### Effect of `eps`

- **Too small:** few points are core, so clusters fragment and noise increases.
- **Too large:** neighbourhoods bridge the gaps, so clusters merge, eventually into one.

`eps` is a distance, so it depends on the units and spread of the features. If features are on different scales, the one with the largest spread dominates. Scale features before fitting, and apply the same fitted scaler to new data.

## 3. Scoring new points

DBSCAN does not define how to label a point that was not in the training data. A new point can change the counts of its neighbours, turn some of them into core points and even join two clusters. For this reason, scikit-learn's `DBSCAN` has `fit_predict` but no `predict`.

The page compares three rules. Let $c^{\ast}(x)$ be the core point nearest to $x$.

### Frozen clusters

```math
\hat{\ell}(x) =
\begin{cases}
\ell(c^{\ast}(x)) & \text{if } d(x, c^{\ast}(x)) \le \varepsilon \\
-1 & \text{otherwise}
\end{cases}
```

This keeps the fitted clusters fixed and stays close to DBSCAN's own definition. It can return noise. Applied to the training data, it reproduces the labels of core and noise points exactly. A border point within reach of two clusters may get a different label, because this rule picks the nearest core point rather than the first cluster to arrive.

### 1-NN classifier

```math
\hat{\ell}(x) = \ell(c^{\ast}(x))
```

This is the same rule without the distance check, so every new point gets a cluster, however far away it is. It suits cases where every item must have a group. It does not suit anomaly detection.

Any classifier trained on the cluster labels has the same limitation, unless you add a distance cutoff or treat noise as a class of its own. A noise class is often hard to learn, because noise points are scattered and share no common region.

### Refit

Run DBSCAN again on the old and new data together. This is the only rule that lets the structure change. It has two consequences:

- IDs may change, so clusters must be matched between runs, for example by largest overlap.
- Existing labels may change. The page's **Add a bridge** button shows this: a few new points between two clusters can merge them.

Another option, not included on the page, is HDBSCAN. The `hdbscan` library offers `approximate_predict`, which assigns new points to a fixed hierarchy.

## 4. Measuring cluster quality

Without true labels there is no accuracy to compute. Each measure below encodes its own idea of a good cluster, so different measures can prefer different models.

| Measure | Needs true labels? | Range | What it rewards |
|---|---|---|---|
| Silhouette | No | −1 to 1 | Compact, well-separated groups |
| DBCV | No | −1 to 1 | Dense groups separated by sparse regions |
| Stability | No | −0.5 to 1 | Groupings that survive resampling |
| ARI against truth | Yes | −0.5 to 1 | Agreement with known groups |
| Prediction strength | No | 0 to 1 | Groupings that carry over to held-out data |

### Silhouette

For a point $i$ in cluster $C$, let $a(i)$ be its mean distance to the other points in $C$, and $b(i)$ the smallest mean distance from $i$ to the points of any other cluster.

```math
s(i) = \frac{b(i) - a(i)}{\max\lbrace a(i), b(i) \rbrace}
```

The score is the mean of $s(i)$. A point alone in its cluster scores 0. At least two clusters are needed.

**Why it can mislead for DBSCAN.** In a long or curved cluster, points at opposite ends are far apart, so $a(i)$ is large even if the cluster is correct. Silhouette therefore tends to prefer compact, round clusters, which are what k-means produces.

**Noise.** Silhouette has no concept of noise, so you have to choose how to treat it:

- **Drop noise points:** this can flatter DBSCAN, because the hardest points are removed.
- **Keep them as one cluster:** this happens if you pass raw labels to `silhouette_score`. The noise points are scattered, which usually lowers the score.

Report the share of noise either way.

### DBCV

Density-Based Clustering Validation compares the sparsest part inside each cluster with the densest path between clusters.

**Step 1: core distance.** For a point $x$ in a cluster $C$ of size $n_C$, with $p$ features:

```math
a_{\text{core}}(x) = \left( \frac{1}{n_C - 1} \sum_{y \in C, \, y \ne x} \frac{1}{d(x, y)^{p}} \right)^{-1/p}
```

This is an inverse measure of local density. It is small where points are packed closely.

**Step 2: mutual reachability distance.**

```math
d_{\text{mr}}(x, y) = \max\lbrace a_{\text{core}}(x), \; a_{\text{core}}(y), \; d(x, y) \rbrace
```

**Step 3: spanning tree.** Build a minimum spanning tree of each cluster using $d_{\text{mr}}$. Points with more than one edge are internal nodes, and edges between them are internal edges.

- **Density sparseness** $\text{DSC}(C)$ is the longest internal edge of the tree.
- **Density separation** $\text{DSPC}(C_i, C_j)$ is the smallest $d_{\text{mr}}$ between internal nodes of the two clusters.

**Step 4: validity.**

```math
V(C_i) = \frac{\min_{j \ne i} \text{DSPC}(C_i, C_j) - \text{DSC}(C_i)}{\max\lbrace \min_{j \ne i} \text{DSPC}(C_i, C_j), \; \text{DSC}(C_i) \rbrace}
```

```math
\text{DBCV} = \sum_{i} \frac{|C_i|}{n} V(C_i)
```

Here $n$ includes noise points, so noise lowers the score.

**Ties matter.** Many edges can have the same mutual reachability distance, because one core distance often sets the value for several pairs. Different valid spanning trees then have different internal nodes and give different scores. The page follows the tie-breaking used in `hdbscan.validity.validity_index`, so its values match that library. Other implementations may differ.

### Adjusted Rand index (ARI)

ARI compares two groupings of the same points by looking at pairs. Let $n_{ij}$ be the number of points in group $i$ of the first grouping and group $j$ of the second, with row totals $a_i$ and column totals $b_j$.

```math
\text{ARI} = \frac{\sum_{ij} \binom{n_{ij}}{2} - E}{\frac{1}{2}\left[ \sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2} \right] - E},
\qquad
E = \frac{\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}}{\binom{n}{2}}
```

$E$ is the agreement expected by chance if the group sizes are fixed.

- 1 means the groupings are identical, whatever the IDs are called.
- 0 is the average for random groupings.
- The minimum is −0.5.

The two groupings can have different numbers of groups. If noise labels are left in, ARI treats all noise points as one group. The page does this.

### Stability

If a grouping reflects real structure, small changes in the sample should not alter it much. The page:

1. Fits the model on all the data.
2. Draws a random 90% of the rows and fits again.
3. Computes ARI between the two labellings of the shared rows.
4. Repeats this 20 times and takes the average.

High stability is necessary for a trustworthy grouping, but it is not sufficient. K-means can split two moons the same wrong way every time.

### Usefulness

The strongest evidence is often external. Check whether the clusters differ on variables that were not used to build them, or whether they improve a decision or a downstream model. The page cannot show this because its data has no context.

## 5. Choosing the parameters

### Start with `min_samples`

A common starting point is twice the number of features. Use a larger value for noisy or large datasets. Higher values require denser neighbourhoods, which removes weak clusters and adds noise.

### Then read `eps` from the k-distance plot

For each point, find the distance to its $m$-th nearest point, counting the point itself. Sort these distances in ascending order.

With this way of counting, the plot has an exact meaning:

```math
x \text{ is core} \iff d_{(m)}(x) \le \varepsilon
```

Here $d_{(m)}(x)$ is the distance from $x$ to its $m$-th nearest point. If you draw a horizontal line at height $\varepsilon$, every point below or on it is core.

The usual advice is to choose $\varepsilon$ near the elbow, where the curve turns sharply upwards. The page finds the elbow by rescaling both axes to run from 0 to 1 and taking the point furthest below the straight line joining the two ends. This is a simplified form of the Kneedle method. The elbow is a starting point, not an answer, and on real data it is often unclear.

### Check a sweep of `eps`

Plot the number of clusters and the share of noise over a range of $\varepsilon$. A wide flat stretch in the number of clusters means the result does not depend on a precise choice. If a small change in $\varepsilon$ changes the number of clusters, treat the result with caution.

### When no single `eps` works

DBSCAN uses one density threshold everywhere. If clusters have very different densities, an $\varepsilon$ wide enough for the loose cluster can merge the tight ones, and an $\varepsilon$ small enough to separate the tight ones can turn the loose cluster into noise. HDBSCAN was designed for this case: it builds a hierarchy over all density levels and selects the most persistent clusters.

## 6. Prediction strength

Tibshirani and Walther (2005) treat clustering as a prediction problem: do clusters found in one half of the data predict which points belong together in the other half?

### Method

1. Split the data at random into halves A and B.
2. Cluster each half separately.
3. Assign the points of B to the clusters of A.
4. For each cluster in B, find the share of its point pairs that also fall in the same cluster under A's assignment.
5. Take the lowest share over the clusters of B.

Let $B_1, \dots, B_k$ be the clusters found in B, with sizes $n_1, \dots, n_k$, and let $g_A(x)$ be the cluster of A assigned to $x$.

```math
\text{ps}(k) = \min_{1 \le j \le k} \; \frac{1}{n_j (n_j - 1)} \sum_{x, y \in B_j, \; x \ne y} \mathbf{1}\left[ g_A(x) = g_A(y) \right]
```

Taking the minimum makes the test strict, because one unreliable cluster is enough to fail. For a single cluster the score is always 1 with k-means. The authors suggest choosing the largest $k$ with a score above 0.8 or 0.9, averaged over several splits.

### Adaptation for DBSCAN

The original method varies $k$ and assigns points to the nearest centroid. DBSCAN has neither, so **the version on the page is an adaptation, not part of the published method:**

- It varies $\varepsilon$ instead of $k$.
- It assigns points of B with the frozen rule from section 3.
- A pair that includes a point assigned to noise counts as not kept together.
- It reduces `min_samples` to about half, because each half of the data has about half the density. The neighbour count includes the point itself, so the adjusted value is $(m - 1)/2 + 1 = (m + 1)/2$, rounded, with a minimum of 2.

### Reading the result

- **A high score with one cluster says little.** At large $\varepsilon$ everything merges, so there is nothing left to disagree about. Always read the score with the number of clusters.
- **A low score can come from the split itself.** Halving the data makes it sparser, so chains of core points can break even if the full fit is correct.
- **A high score means the grouping repeats, not that it is right.** K-means with $k = 2$ passes on the two moons, although it cuts across both.
- **The score is not symmetric.** If B splits a cluster that A keeps whole, all pairs still agree. The curves on the page therefore score each split in both directions and average the results.

### Splitting to train a classifier

Clustering one half and training a classifier on the other does not make the clusters more robust. The second half has no labels of its own, so it must first be labelled by a rule learned from the first half. The classifier then only imitates that rule.

High held-out accuracy of such a classifier does not validate the clusters either. K-means on uniform noise gives labels that are very easy to predict, because the boundaries are simple.

If clusters are used as features in a supervised model, a split is essential. Fit the scaler and the clustering on the training fold only, then score the test fold. Otherwise information leaks from the test data.

## 7. Explaining clusters with SHAP

SHAP explains a function that takes a row and returns a number. DBSCAN has no such function, so one has to be supplied.

### Surrogate classifier

Train a classifier on the cluster labels and explain its predicted probability for one cluster. The page uses a random forest.

**Check fidelity first.** SHAP values describe the classifier, not DBSCAN. If the classifier does not reproduce the labels on data it has not seen, its explanations say little about the clusters. The page reports the share of each group recovered by out-of-bag trees, which are the trees that did not see the point.

### Shapley values

Let $f$ be the function to explain and $F$ the set of features. The value $v(S)$ of a subset $S$ is the average prediction if the features in $S$ are fixed at the values of $x$ and the rest are taken from background data:

```math
v(S) = \frac{1}{n} \sum_{i=1}^{n} f(x_S, \, x_{i, F \setminus S})
```

The Shapley value of feature $j$ averages its contribution over all orders in which features can be added:

```math
\phi_j = \sum_{S \subseteq F \setminus \lbrace j \rbrace} \frac{|S|! \, (|F| - |S| - 1)!}{|F|!} \left[ v(S \cup \lbrace j \rbrace) - v(S) \right]
```

With two features this reduces to a formula that can be computed exactly:

```math
\begin{aligned}
\phi_1 &= \tfrac{1}{2}\left[ v(\lbrace 1 \rbrace) - v(\varnothing) + v(\lbrace 1, 2 \rbrace) - v(\lbrace 2 \rbrace) \right] \\
\phi_2 &= \tfrac{1}{2}\left[ v(\lbrace 2 \rbrace) - v(\varnothing) + v(\lbrace 1, 2 \rbrace) - v(\lbrace 1 \rbrace) \right]
\end{aligned}
```

The values always add up to the gap between this prediction and the average:

```math
f(x) = v(\varnothing) + \phi_1 + \phi_2
```

This is the **interventional** form of SHAP. If you create `shap.TreeExplainer` without background data, it uses a path-dependent form that handles missing features differently, so its values will not match exactly.

### Noise: an exact breakdown without SHAP

A point is noise if its distance to the nearest core point exceeds $\varepsilon$. With Euclidean distance, the squared distance is already a sum over features:

```math
d(x, c^{\ast})^2 = \sum_{j=1}^{p} (x_j - c^{\ast}_j)^2,
\qquad
\text{share}_j = \frac{(x_j - c^{\ast}_j)^2}{d(x, c^{\ast})^2}
```

This gives an exact answer to "which feature makes this point noise?". It also avoids the main weakness of a surrogate, which often reproduces noise poorly.

### Limits

- **Circularity.** The clusters were built from these features, so finding that the features separate them is not evidence that the clusters are real.
- **Averages can hide structure.** In a curved cluster, a feature may raise the probability for some members and lower it for others.
- **Correlated features** share credit in a way that can be partly arbitrary. The background average can also create combinations that never occur in the data.
- **A simpler summary may be enough.** A table of each cluster's medians against the overall medians is often clearer.

## 8. Common mistakes

| Mistake | Why it matters | What to do |
|---|---|---|
| Not scaling features | `eps` is a distance, so the feature with the largest spread dominates | Scale first and reuse the same scaler |
| Selecting a model by silhouette alone | It favours round clusters | Add DBCV and stability |
| Dropping noise without saying so | The score only covers the easy points | Report the share of noise |
| Comparing cluster IDs between runs | IDs are arbitrary | Match by overlap or use ARI |
| Treating high classifier accuracy as validation | It only shows that the labels are easy to copy | Use prediction strength or external outcomes |
| Treating stability as proof | A wrong grouping can be stable | Check against variables not used for clustering |
| Explaining noise with a surrogate | The surrogate may not reproduce noise | Use the distance breakdown |
| Using `oob_score` with `class_weight="balanced"` in scikit-learn 1.9 | The bootstrap draws rows using the class weights, so some rows are never out of bag and have no valid score | Use `cross_val_predict` |

## 9. Implementation details

Everything runs in the browser in plain JavaScript, with no libraries or build step. Only the fonts load from outside (Google Fonts), and the page falls back to system fonts without them. All data is simulated from a fixed seed. Each dataset has 240 to 256 points with the default seed, in a 10 by 6 plane.

| Component | Setting |
|---|---|
| Distance | Euclidean, all pairs |
| Cluster numbering | Order of the first core point, as in scikit-learn |
| K-means | k-means++ starts, keeping the best of 20 runs (8 in the stability test, 6 in the prediction strength curves) |
| Stability | 20 refits on random 90% samples |
| `eps` sweep | 0.10 to 2.00 in steps of 0.02 |
| Prediction strength curves | 10 random splits, both directions, `eps` in steps of 0.05 |
| Missing scores | A point on the prediction strength curve needs a valid score in at least half of the 20 comparisons |
| Random forest | 50 trees, one random feature tried first at each split, at least 2 rows per leaf, equal total weight per group |
| SHAP background | All data points |

### Checks against other libraries

| Quantity | Compared with | Result |
|---|---|---|
| DBSCAN labels, silhouette, ARI | scikit-learn | Match on 45 test runs |
| DBCV | `hdbscan.validity.validity_index` | Match on 45 test runs, to within 0.0001 |
| SHAP values | `shap.ExactExplainer` | Match on all five datasets |
| Prediction strength | Direct count over all pairs | Match on 200 random cases |

The random forest is a small independent implementation, so its predictions are similar to scikit-learn's but not identical.

## 10. Default results

These are the values with the first sample of each dataset and the default settings. Pairs are DBSCAN / k-means.

| Dataset | `eps` | `min_samples` | $k$ for k-means | Clusters found by DBSCAN | Noise points |
|---|---|---|---|---|---|
| Two moons | 0.50 | 7 | 2 | 2 | 14 of 252 |
| Three round blobs | 0.50 | 7 | 3 | 3 | 22 of 251 |
| Ring around a blob | 0.65 | 6 | 2 | 2 | 5 of 254 |
| Uneven density | 0.35 | 7 | 3 | 4 | 64 of 256 |
| No structure | 0.55 | 7 | 3 | 11 | 120 of 240 |

| Dataset | Silhouette, noise dropped | DBCV | Stability | ARI against truth |
|---|---|---|---|---|
| Two moons | 0.36 / 0.47 | 0.46 / −0.44 | 1.00 / 1.00 | 0.92 / 0.18 |
| Three round blobs | 0.76 / 0.70 | 0.69 / 0.42 | 0.99 / 0.99 | 0.95 / 0.84 |
| Ring around a blob | 0.07 / 0.32 | 0.35 / −0.66 | 1.00 / 0.62 | 0.92 / 0.00 |
| Uneven density | 0.72 / 0.67 | 0.43 / 0.40 | 0.98 / 0.97 | 0.87 / 0.44 |
| No structure | 0.52 / 0.38 | 0.24 / −0.30 | 0.71 / 0.99 | not available |

Average prediction strength for k-means:

| Dataset | $k=1$ | $k=2$ | $k=3$ | $k=4$ | $k=5$ |
|---|---|---|---|---|---|
| Two moons | 1.00 | 0.82 | 0.65 | 0.53 | 0.49 |
| Three round blobs | 1.00 | 0.89 | 0.98 | 0.69 | 0.53 |
| Ring around a blob | 1.00 | 0.53 | 0.43 | 0.46 | 0.68 |
| Uneven density | 1.00 | 1.00 | 0.51 | 0.52 | 0.53 |
| No structure | 1.00 | 0.84 | 0.66 | 0.44 | 0.43 |

What these show:

- **Two moons and ring:** silhouette prefers k-means, but DBSCAN is much closer to the true groups. DBCV ranks them correctly.
- **Three round blobs:** all the measures agree or tie, and prediction strength picks the correct $k = 3$.
- **Two moons, stability:** k-means scores 1.00 while being wrong.
- **No structure:** DBSCAN reaches a silhouette of 0.52 on random points once noise is dropped, and k-means just passes prediction strength at $k = 2$. No single score proves that structure exists.

## 11. References

**DBSCAN and HDBSCAN**

- Ester, M., Kriegel, H.-P., Sander, J. and Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of KDD-96*, 226–231.
- Schubert, E., Sander, J., Ester, M., Kriegel, H.-P. and Xu, X. (2017). DBSCAN revisited, revisited: why and how you should (still) use DBSCAN. *ACM Transactions on Database Systems*, 42(3), article 19. <https://doi.org/10.1145/3068335>
- Campello, R. J. G. B., Moulavi, D. and Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD 2013*, 160–172.

**Validation**

- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
- Moulavi, D., Jaskowiak, P. A., Campello, R. J. G. B., Zimek, A. and Sander, J. (2014). Density-based clustering validation. *Proceedings of the 2014 SIAM International Conference on Data Mining*, 839–847. <https://doi.org/10.1137/1.9781611973440.96>
- Hubert, L. and Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2, 193–218.
- Chacón, J. E. and Rastrojo, A. I. (2023). Minimum adjusted Rand index for two clusterings of a given size. *Advances in Data Analysis and Classification*, 17, 125–133. <https://doi.org/10.1007/s11634-022-00491-w>
- Tibshirani, R. and Walther, G. (2005). Cluster validation by prediction strength. *Journal of Computational and Graphical Statistics*, 14(3), 511–528.

**K-means and elbow detection**

- Arthur, D. and Vassilvitskii, S. (2007). k-means++: the advantages of careful seeding. *Proceedings of SODA 2007*, 1027–1035.
- Satopää, V., Albrecht, J., Irwin, D. and Raghavan, B. (2011). Finding a "kneedle" in a haystack: detecting knee points in system behavior. *ICDCS Workshops 2011*, 166–171.

**Explanation**

- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Shapley, L. S. (1953). A value for n-person games. *Contributions to the Theory of Games II*, 307–317.
- Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
- Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
