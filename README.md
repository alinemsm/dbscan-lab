# DBSCAN lab

An interactive page that shows how DBSCAN is trained, used to score new points, evaluated, tuned and explained. It runs in the browser with no installation or build step.

![Two curved clusters part way through training, with the steps of the algorithm listed beside the plot](screenshot.png)

<!-- After turning on GitHub Pages, replace this comment with a link to the live page:
**[Open the live page](https://alinemsm.github.io/dbscan-lab/)** -->

## What it covers

| Section | What you can do |
|---|---|
| Training | Step through the algorithm and see why each point becomes core, border or noise |
| Scoring | Add new points and compare three rules: frozen clusters, a 1-NN classifier and a full refit |
| Quality | Compare DBSCAN with k-means on silhouette, DBCV, stability and adjusted Rand index |
| Tuning | Choose `eps` from the k-distance plot and a sweep of cluster counts |
| Prediction strength | Split the data in half and test whether the clusters carry over |
| Explaining | See SHAP values from a classifier trained on the cluster labels, and why a point is noise |

There are five simulated datasets: two moons, round blobs, a ring around a blob, clusters of uneven density, and random points with no structure.

## Run it

Download the repository and open `index.html` in a browser.

## Things to try

1. **Two moons, Quality:** silhouette prefers k-means (0.47 against 0.36), although DBSCAN is much closer to the true groups (ARI 0.92 against 0.18).
2. **Two moons, Scoring, "Add a bridge":** a few new points merge two clusters after a refit. This is why DBSCAN has no built-in `predict`.
3. **Uneven density:** move `eps` and see why one density threshold cannot suit every cluster.
4. **No structure:** both methods still return clusters from random points.

## Theory

[THEORY.md](THEORY.md) explains the definitions, formulas and assumptions behind each section, with references. It also lists the exact settings and the default results.

The DBSCAN version of prediction strength is an adaptation. The original method (Tibshirani and Walther, 2005) was written for a chosen number of clusters and nearest centroids.

## Accuracy

The calculations are written in plain JavaScript and were checked against established libraries:

- DBSCAN labels, silhouette and adjusted Rand index match scikit-learn.
- DBCV matches `hdbscan`.
- SHAP values match the exact method in `shap`.

The page is for learning. For real analysis, use those libraries directly.

## Limitations

- The data is simulated and has only two features, so everything can be plotted.
- HDBSCAN is discussed in the theory but not implemented.
- The random forest is a small independent version, so its predictions differ slightly from scikit-learn's.

## Credits

Built with help from Claude, Anthropic's AI model.

## Licence

[MIT](LICENSE)
