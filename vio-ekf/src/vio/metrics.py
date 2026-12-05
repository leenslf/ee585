"""Evaluation metrics. Definitions: docs/metrics.md.

- NEES per time step (4 dof; heading error wrapped) and averaged over Monte Carlo
  runs, with chi^2 bounds
- NIS from logged innovations
- +/-3 sigma error envelopes for x, y, psi, v
- ATE / RPE in the xy plane via evo (associate, align per docs/metrics.md, then compute)

TODO: implement.
"""
