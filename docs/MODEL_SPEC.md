# Frozen physical and numerical model (version 1)

This file is the normative implementation contract for experiment family
`model-v1`. Lengths are measured in free-space wavelengths. A change to a
frozen choice creates a new model version and configuration hash.

## Coordinates, excitation, and objective

- Cartesian axes are right-handed. Polar angle `theta` is measured from `+z`;
  azimuth `phi` is measured from `+x` toward `+y`. The unit direction is
  `[sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)]`.
- The wavelength is `lambda0 = 1`, hence `k0 = 2*pi` radians/wavelength.
- Elements are isotropic point radiators with equal-amplitude, equal-phase
  currents `w_i=1/sqrt(Na)`. Element pattern, coupling, loss, matching, and feed
  constraints are excluded and must be described as limitations.
- The physical metric is normalized linear directivity
  `D=|sum exp(j k0 r_i.a)|^2 / sum_ik sinc(k0 |r_i-r_k|)` with
  `sinc(x)=sin(x)/x`; no extra `4*pi` is present. Optimization maximizes
  natural `log(D)`. Reports store both `D` and `10 log10(D)` dBi.

## Array and material coordinates

- Nominal array: `M=3` radial tentacles, `N=4` elements per tentacle in smoke
  and configurable values in campaigns. Undeformed tentacle base headings are
  uniformly separated over `[0,2*pi)`.
- Each tentacle has fixed total material length `L=1 lambda`.
- Elements occupy common global material fractions `(j+1)/(N+1)`, excluding
  joint/base endpoints. These fractions are identical for 2SMM and SWMM.

## 2SMM

For tentacle `m`, parameter order is
`[A1,A2,v1,v2,phase1,phase2,sweep]`. The axial displacement is
`z(l)-z(0)` where `z(l)=sum_r A_r sin(v_r l+phase_r)`. The in-plane material
coordinate is the midpoint quadrature of
`u(l)=integral_0^l sqrt(1-(dz/dl)^2) dl`, oriented at the base heading plus
`sweep`.

Bounds: `A in [-0.15,0.15] lambda`, `v in [pi/2,2*pi] rad/lambda`, phase in
`[-pi,pi] rad`, sweep in `[-pi/6,pi/6] rad`.

## SWMM

The nominal model uses two articulated segments. Joint mechanics are explicitly
`C0`: positions concatenate exactly, while tangent jumps are permitted and are
not described as a continuously differentiable soft body. Parameter order per
segment is `[A,v,phase,length,sweep]`. Local segment displacement and in-plane
arc coordinate use the same inextensible sinusoidal rule as above. Segment
heading equals the tentacle base heading plus the cumulative joint sweeps.

Bounds: `A in [-0.15,0.15] lambda`, `v in [pi/2,2*pi] rad/lambda`, phase in
`[-pi,pi]`, segment length in `[0.25,0.75] lambda` with exact sum `1 lambda`,
and joint sweep in `[-pi/6,pi/6]`. Segment count and motion restrictions are
configuration-controlled E3/E8 ablations.

## Feasibility and physical-resource matching

- Both models enforce the sufficient slope constraint `sum |A_r v_r| <= 0.8`
  locally (one term for each SWMM segment), strictly inside the physical domain.
- Both enforce the same dimensionless actuation proxy: material-average
  squared axial slope `E=(1/L) integral (dz/dl)^2 dl <= 0.16`, corresponding to
  RMS slope at most `0.4`. This proxy is not claimed to be calibrated actuator
  energy; E7 varies it and reports it by name.
- The deterministic map is a *feasibility retraction*, not an asserted
  Euclidean projection. It sanitizes nonfinite inputs, clips independent box
  constraints, projects SWMM lengths onto a bounded simplex, then uniformly
  scales amplitudes for slope and effort. Scaling amplitudes cannot re-violate
  a box, length, phase, frequency, or sweep constraint. Slack constraints use
  scale exactly one, making feasible inputs fixed points.
- Off-diagonal element collisions use the analytic even-power continuation of
  `sinc(k sqrt(d2))` near zero; diagonal distances are excluded before square
  roots and contribute exactly one. Invalid unretracted geometry produces
  nonfinite values rather than being made physical by an arc-length clamp.

## Optimization and learning

- Canonical Projected SPSA uses exponential-average momentum
  `m_t=beta*m_{t-1}+(1-beta)*g_hat`, candidate-only monotone acceptance, and
  exact executed-evaluation accounting (initial incumbent: one; each step:
  two probes plus one candidate). Schedules and perturbation position continue
  from state; polish never restarts them.
- Encoders consume Cartesian unit directions. DU layers invoke the identical
  SPSA transition. Deterministic deployment perturbations are stored in the
  final archive. Optional straight-through hard acceptance is labeled a
  training surrogate; finite-difference and inter-layer detachment are explicit
  configuration flags.
- Eager PyTorch is authoritative. Reference validation uses float64/complex128.
  Campaign dtype defaults to float64 until the E0 precision-sensitivity gate
  selects another dtype. AMP is disabled.

## Nominal operational domain and reporting

Directions are uniform in solid angle over the unobstructed upper hemisphere:
`theta in [0,pi/2]`, `phi in [0,2*pi)`. Full-sphere grids are used for the
independent directivity oracle and mandatory radiation-pattern measurements,
not as the training-domain assumption. Units are radians internally and degrees
only in labeled artifacts/figures.

