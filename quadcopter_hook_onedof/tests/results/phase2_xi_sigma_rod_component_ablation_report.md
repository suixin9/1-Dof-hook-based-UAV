# Rod-state component ablation

## Setup

The existing 600 rigid-hook trials were reused without running new simulation.
All models use the same 5-fold stratified group cross-validation repeated five
times. Repeats of the same nominal command remain in one fold.

The compared descriptors are

\[
X_0=[\Delta p_z,v_n,v_t],\quad
X_\beta=X_0\cup\{\beta\},\quad
X_{\dot\beta}=X_0\cup\{\dot\beta\},\quad
X_{\beta\dot\beta}=X_0\cup\{\beta,\dot\beta\}.
\]

## Results

| Descriptor | Balanced accuracy | ROC AUC | Brier score |
|---|---:|---:|---:|
| \(X_0\) | 0.628 +/- 0.098 | 0.735 +/- 0.090 | 0.197 +/- 0.034 |
| \(X_\beta\) | 0.700 +/- 0.095 | 0.806 +/- 0.090 | 0.176 +/- 0.042 |
| \(X_{\dot\beta}\) | 0.668 +/- 0.100 | 0.801 +/- 0.087 | 0.180 +/- 0.044 |
| \(X_{\beta\dot\beta}\) | 0.706 +/- 0.091 | 0.811 +/- 0.084 | 0.173 +/- 0.037 |

Paired with \(X_0\), adding \(\beta\) improves balanced accuracy by 0.071 and
AUC by 0.072. Both changes are positive in 22/25 folds. Adding
\(\dot\beta\) improves balanced accuracy by 0.039 (17/25 positive folds) and
AUC by 0.066 (25/25 positive folds).

Paired directly against \(X_{\beta\dot\beta}\), the \(\beta\)-only model is
lower by 0.0067 balanced accuracy and 0.0045 AUC. The \(\beta\)-only model wins
11 folds and the full model wins 14 folds for both metrics; their Brier scores
favor the \(\beta\)-only model in 13 folds and the full model in 12. The small
average difference is therefore not stable
across folds and is much smaller than the fold-to-fold variation.

## Decision

The inertial rod angle \(\beta\) carries most of the useful rod-state
information. The rate \(\dot\beta\) is informative, especially as a ranking
feature measured by AUC, but its incremental benefit after \(\beta\) is small
in the current data.

For the current paper and the next capture-map experiment, use the provisional
minimal descriptor

\[
[\Delta p_z,v_n,v_t,\beta].
\]

Continue logging \(\dot\beta\), and reassess it when a larger independent
dataset is available. This result supports practical model reduction to 4D; it
does not constitute a formal non-inferiority or sufficiency proof.
