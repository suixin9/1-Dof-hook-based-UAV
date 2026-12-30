# Manuscript method and figure captions

## Hook-Tip Planning and Quadrotor Reconstruction

The passive hinge constrains the rod to swing in the sagittal plane. Let $\boldsymbol x_Q$, $\boldsymbol x_E$, and $\boldsymbol x_H$ denote the quadrotor center of mass, the straight rod end, and the physical hook tip. The hinge is located at the quadrotor center of mass in the simulation model. For a rod of length $L$ and inertial inclination $\beta$, define $\boldsymbol\ell=(\sin\beta,0,-\cos\beta)^\top$ and the bend offset $\boldsymbol D(\beta)$ from the rod end to the hook tip. Then

$$
\boldsymbol x_E=\boldsymbol x_Q+L\boldsymbol\ell,\qquad
\boldsymbol x_H=\boldsymbol x_E+\boldsymbol D(\beta).
$$

The target set is a disk centered at $\boldsymbol x_P$ in the payload hook opening. Its plane basis is $\boldsymbol B_P$ and its effective radius is $r_{\rm cap}$. The endpoint is constrained to $\boldsymbol x_P+\boldsymbol B_P\boldsymbol\rho$ with $\lVert\boldsymbol\rho\rVert_2\le r_{\rm cap}$. For the straight approaches reported here, the planned endpoint is the disk center. A quintic polynomial interpolates the initial hook-tip position, velocity, and acceleration and the prescribed terminal position, forward velocity, and acceleration.

During the pre-contact approach, the tensile rod is approximated as a taut link with equivalent suspended mass $m_E$. With upward unit vector $\boldsymbol e_z$ and gravity magnitude $g$, its axial balance is $m_E(\ddot{\boldsymbol x}_E+g\boldsymbol e_z)=-T\boldsymbol\ell$. The approximation $\ddot{\boldsymbol x}_E\approx\ddot{\boldsymbol x}_H$ gives the desired direction

$$
\boldsymbol\ell^d
=-\frac{\ddot{\boldsymbol x}_H^d+g\boldsymbol e_z}
{\lVert\ddot{\boldsymbol x}_H^d+g\boldsymbol e_z\rVert_2}.
$$

The inclination $\beta^d=\operatorname{atan2}(\ell_x^d,-\ell_z^d)$ rotates the measured bend offset. The quadrotor reference follows from $\boldsymbol x_Q^d=\boldsymbol x_H^d-\boldsymbol D(\beta^d)-L\boldsymbol\ell^d$. Its velocity and acceleration are obtained by differentiating this full relation. The reconstructed reference is tracked by the geometric controller.

## Figure 3. Validation of the Dynamic Approximation

Axial tension and acceleration of the suspended assembly. (a) The taut-link estimate uses the measured hook-tip acceleration. The rigid-body axial tension is the hinge force projected onto the rod toward the aircraft. (b) Measured world-frame forward and vertical acceleration components of the straight rod end $E$ and the physical hook tip $H$. Panels (a) and (b) use the 0.75 m HT trial before hook contact. (c) RMS and peak values of $\lVert\ddot{\boldsymbol x}_H-\ddot{\boldsymbol x}_E\rVert_2/\lVert\ddot{\boldsymbol x}_E+g\boldsymbol e_z\rVert_2$ over the approach at each distance. The dotted time marker denotes the planned approach endpoint.

## Figure 4. Comparison of COM and Hook Tip Trajectory Planning

Representative 0.75 m approach with a nominal terminal forward speed of 1.50 m/s. (a) Measured quadrotor CoM and hook-tip paths from the no-contact rollouts, with the desired HT tip path shown dashed. The carrier silhouettes are orthographic outlines of archived HT poses. (b) Measured forward acceleration of the quadrotor CoM. (c) Inertial rod inclination. Filled markers show the peak magnitude during the planned approach. Open markers show the measured inclination at each plane crossing. (d) Local hook-tip paths in the payload frame. The green segment is the section of the target disk in the sagittal plane, and the open markers indicate the interpolated crossing positions.

## Figure 5. Dynamic Grasping Performance

Representative 0.75 m dynamic pickup using a 0.5 ms physics step. (a) MuJoCo snapshots of approach, first hook contact, lift, and forward carry, with an enlarged contact view at each trial's peak resultant. The lift and carry frames correspond to 0.10 m and 0.45 m of box-bottom clearance, respectively. (b) Measured box-bottom clearance. (c) Resultant contact force on the payload near pickup. (d) Measured passive hinge angle with the maximum post-contact magnitude marked. (e) Measured quadrotor CoM forward velocity. Open markers indicate first hook contact. The dotted time marker denotes the planned approach endpoint.

The representative trials both completed pickup and lift. At contact, the measured hook-tip forward speeds were 2.538 m/s for COM and 2.130 m/s for HT. The peak force was 5.497 N for COM and 2.792 N for HT, while the peak post-contact hinge angle decreased from 40.09° to 32.55°. These observations describe the selected deterministic scenario.
