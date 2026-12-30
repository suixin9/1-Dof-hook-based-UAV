# Main-paper simulation figure captions

## Fig. 1

**Overview of dynamic passive-hook capture and the proposed planning framework.**
(a) A high-speed approach produces lock-region entry, after which the passive hook
either remains in the lock region or escapes. (b) Because the passive joint
allows the hook to swing, a quadrotor center-of-mass trajectory does not uniquely
prescribe the hook-tip trajectory. (c) The proposed framework plans the hook-tip
motion with a geometric retention margin, reconstructs the pre-contact vehicle
reference using a tensile surrogate, and evaluates the subsequent contact
evolution with the rigid-hook model.

## Fig. 2

**Quadrotor-passive-hook model and hook-tip trajectory construction.**
(a) System geometry and principal notation; \(\alpha\) is the body-relative
passive-joint angle and \(\beta\) is the inertial rod angle. (b) Pre-contact reconstruction from
the desired hook-tip trajectory to the quadrotor center-of-mass reference and
geometric tracking controller. (c) Representative desired and simulated hook-tip
tracking at an approach speed of 1.5 m/s. The lower trace shows
\(e_H=\|\mathbf p_H-\mathbf p_H^d\|\). The dotted line denotes first contact,
at which the plotted tracking histories terminate; the horizontal axis extends
slightly beyond the event only to keep the contact marker visually explicit.

## Fig. 3

**Validation of the tensile pre-contact planning regime.** (a) The planned
surrogate tension remains strictly positive over the pre-contact interval, with
\(T_{\min}=0.901\,\mathrm{N}\). (b) The normalized surrogate tension
\(T_{\rm plan}/m_L\) and rigid-hook axial force \(F_{\rm axial}/m_h\) both remain
positive and follow the same tensile-regime trend before first contact; their
minima are 9.01 and 9.02 N/kg, respectively. Because the two quantities use
different mass normalizations, the comparison verifies consistency of the
adopted tensile pre-contact assumption and does not establish full dynamic
equivalence or equality of the unnormalized force magnitudes.

## Fig. 4

**Lock-region entry does not imply sustained passive capture.** (a) Definitions
of no lock-region entry (N), entry followed by escape (E), and sustained capture
(S) using the signed lock margin. (b) Of 900 rigid-hook replay trials, 43 (4.8%)
do not enter the lock region, while 857 (95.2%) attain lock-region entry. Of the
entries, 302 (35.2%) achieve sustained capture and 555 (64.8%) subsequently
escape. (c) Representative post-contact lock-margin trajectories. Both enter the
lock region, but only one remains there. Values below -30 mm are clipped to
-30 mm for display near the entry boundary; this clipping is not a physical or
geometric lower bound. The representative traces are illustrative and separate
from the 900-trial count in (b).

## Fig. 5

**Representative boundary evidence for a finite geometric retention band.**
(a) Sustained-capture rates under ten matched perturbations at four representative
adjacent offset pairs; horizontal bars denote Wilson 95% confidence intervals.
Open and filled markers denote the lower and higher offsets. Three pairs improve
with a positive height increment, whereas the 0.10 m/s pair reverses from 10/10
at +10 mm to 0/10 at +15 mm, showing that the benefit is finite and non-monotonic.
(b) At 1.25 m/s, the nominal 0 mm trajectory enters and then exits the lock
region, while the +5 and +10 mm trajectories remain retained. The displayed lock
margin has a -30 mm visualization floor. (c) For the same 1.25 m/s boundary, all
ten paired perturbations increase
\(I_{\rm lock}^{+}=\int\max(d_{\rm lock}(t),0)\,dt\) from 0 to +5 mm; the mean
increases from 3.623 to 6.987 mm s. This post-hoc mechanism analysis supports a
finite, speed- and phase-dependent retention band and does not identify a
universal optimal offset; +10 mm is retained as the independently validated
conservative implementation for the present system.

## Fig. 6

**Influence of the passive-hook state at first contact on post-contact
retention.** (a) Controlled nominal phase sweeps at 1.25 m/s and zero offset,
combining the 1 and 3 deg initial-amplitude sweeps. Here,
\(I_{\rm lock}^{+}=\int_0^T\max(d_{\rm lock}(t),0)\,dt\). The dashed line denotes
a descriptive split rather than a prescribed phase threshold. (b)
Sustained-capture rates in 40 paired perturbed repeats, with Wilson 95% confidence
intervals. The descriptive split gives 12/21 sustained captures below 90 deg and
1/19 above it under this local controlled condition; it is not interpreted as a
universal capture law. (c) A mechanism interpretation supported by the controlled
studies: the approach condition and passive-hook state jointly shape the
first-contact relative motion, which subsequently influences the post-contact
lock evolution and retention outcome.

## Fig. 7

**Independent multi-speed final evaluation.** Results are shown for 40 paired
unseen perturbations at each of three approach speeds, giving 120 trials per
displayed method and 360 displayed outcomes. (a) Sustained-capture rates for
COM+Offset, pointwise hook-tip planning (HT-Point), and hook-tip planning with the
frozen geometric retention margin (HT-Margin); error bars denote Wilson 95%
confidence intervals. The pooled rates are 15.0%, 60.8%, and 99.2%, respectively.
(b,c) Swing and hook-tip constraint-load statistics conditioned on successful
capture, with sample sizes 18, 73, and 119. Boxes show the interquartile range and
center lines show the median. Here, \(F_{\rm peak}\) is the peak norm of the
equivalent hook-tip force reconstructed from the MuJoCo generalized constraint
forces through the hook-tip translational Jacobian; it is used as a contact-load
measure rather than a single-contact normal force. The frozen protocol contained
a fourth online-selector method (480 total outcomes), reported separately because
its capture reliability is identical to HT-Margin and it does not improve the
defensible final strategy.
