# Phase-2 pre-contact state sufficiency experiment

## Question

Test whether the realized three-dimensional section state

\[
\xi_\Sigma=[\Delta p_{z,\Sigma},v_{n,\Sigma},v_{t,\Sigma}]
\]

is sufficient to describe the sustained-capture outcome, and identify a compact
state extension if it is not.

## Experiment

- Fixed pre-contact section: \(n_\Sigma^T\Delta p=10\,\mathrm{mm}\).
- Command grid: 3 vertical offsets, 4 normal speeds, and 5 tangential speeds
  (60 nominal commands).
- Repeated trials: 10 common initial-condition perturbations per command, 600
  rigid-hook simulations in total.
- Outcomes: 200 sustained captures, 398 transient escapes, and 2 no-contact
  trials. No-contact trials are treated as failures in classification.
- All 600 trials crossed the section before contact. The maximum section
  interpolation residual was \(1.214\times10^{-17}\,\mathrm{m}\).
- Validation uses 5-fold stratified group cross-validation repeated five times.
  The 10 repeats of a nominal command remain in the same fold.

At the section, the pipeline records the actual relative state, actual relative
acceleration, hinge state, body state, and the inertial rod-axis state. The rod
angle \(\beta_\Sigma\) and projected angular rate \(\dot\beta_\Sigma\) are
computed directly from the MuJoCo body rotation, gyro rate, and hinge rate.
The maximum rod-axis norm error was \(4.44\times10^{-16}\), and the maximum
out-of-plane rod-axis component was 0.00968. The directly computed rod angle
differs from the planar identity \(\beta=\alpha+\theta\) by at most
\(1.66\times10^{-5}\,\mathrm{rad}\), confirming that the sampled motion remains
very close to the intended planar model.

## Results

| State supplied to random forest | Balanced accuracy | ROC AUC |
|---|---:|---:|
| 3D state only | 0.628 +/- 0.098 | 0.735 +/- 0.090 |
| + hinge angle \(\alpha\) | 0.687 +/- 0.101 | 0.799 +/- 0.094 |
| + hinge rate \(\dot\alpha\) | 0.669 +/- 0.105 | 0.794 +/- 0.091 |
| + full hinge state | 0.685 +/- 0.096 | 0.798 +/- 0.091 |
| + body pitch/rate | 0.673 +/- 0.087 | 0.799 +/- 0.082 |
| + inertial rod angle \(\beta\) | 0.700 +/- 0.095 | 0.806 +/- 0.090 |
| + inertial rod rate \(\dot\beta\) | 0.668 +/- 0.100 | 0.801 +/- 0.087 |
| + inertial rod state \((\beta,\dot\beta)\) | **0.706 +/- 0.091** | **0.811 +/- 0.084** |
| + actual relative acceleration \((a_n,a_t)\) | 0.699 +/- 0.110 | 0.809 +/- 0.084 |
| + reference acceleration | 0.639 +/- 0.083 | 0.734 +/- 0.080 |
| + out-of-plane state | 0.643 +/- 0.107 | 0.738 +/- 0.099 |

Relative to the 3D baseline, adding \((\beta,\dot\beta)\) increases balanced
accuracy by 0.078 and AUC by 0.076 on average. The paired change is positive in
23/25 folds for balanced accuracy and 24/25 folds for AUC. Its mean Brier score
also decreases by 0.023. The 3D 10-nearest-neighbor neighborhoods contain a
mean opposite-label fraction of 0.242.

### Rod-state component ablation

Adding \(\beta\) alone improves balanced accuracy by 0.071 and AUC by 0.072
relative to the 3D baseline; both changes are positive in 22/25 paired folds.
Adding \(\dot\beta\) alone gives smaller balanced-accuracy improvement (0.039)
but improves AUC by 0.066, with a positive AUC change in all 25 folds.

Relative to the full \((\beta,\dot\beta)\) model, the \(\beta\)-only model is
lower by just 0.0067 in balanced accuracy and 0.0045 in AUC. The \(\beta\)-only
model wins 11 folds and the full model wins 14 folds for both metrics. Thus the
small mean advantage of including \(\dot\beta\) is not stable fold by fold and
is negligible compared with the approximately 0.09 fold-to-fold standard
deviation. This supports practical parity, but it is not a formal non-inferiority
test.

Linear logistic models remain close to chance (3D AUC 0.545; all tested raw
states at or below 0.540), while the nonlinear model extracts useful structure.
Therefore the observed relation is both nonlinear and partially dependent on
state omitted from the original 3D descriptor.

## Conclusion

The experiment supports the hypothesis that
\([\Delta p_z,v_n,v_t]\) is informative but not sufficient as a robust capture
descriptor over the tested neighborhood. The full rod state has the highest
mean score, but the component ablation supports the more parsimonious working
descriptor

\[
\xi_\Sigma^{(4)}=
[\Delta p_{z,\Sigma},v_{n,\Sigma},v_{t,\Sigma},\beta_\Sigma].
\]

Actual relative acceleration is a useful secondary candidate, but combining it
with the rod state does not improve this finite dataset. Its score is close to
the rod-state score relative to the fold-to-fold variation, so the experiment
does not establish a statistically decisive ordering between those two
extensions. The rod state is preferred here because it is a physically
interpretable state variable rather than a differentiated quantity. Reference
acceleration and out-of-plane components provide no stable gain. These
classifier results are diagnostic evidence, not a mathematical proof of
sufficiency. For the current paper, the four-dimensional descriptor is the
preferred minimal model, while \(\dot\beta\) should remain logged and should be
retested on a denser, independently perturbed validation set.
