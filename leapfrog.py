# stolen from prof. Tamayo
"""
Leapfrog (kick-drift-kick / velocity Verlet) integrator with a
``scipy.integrate.solve_ivp``-style interface.

Usage mirrors solve_ivp::

    from leapfrog import leapfrog_ivp

    def fun(t, y):                     # y = [positions..., velocities...]
        x, v = y
        return [v, -x]                 # [dx/dt, dv/dt]

    sol = leapfrog_ivp(fun, (0, 100), [1.0, 0.0], dt=0.01,
                       t_eval=np.linspace(0, 100, 500))
    sol.t, sol.y                       # same shapes/meaning as solve_ivp

Differences from solve_ivp, all forced by what leapfrog is:

* **Fixed step.** Pass ``dt`` (``max_step`` is accepted as an alias). The step
  is shrunk slightly so a whole number of steps lands exactly on ``t_span[1]``.
  ``rtol``/``atol`` have no meaning and are ignored with a warning.
* **State layout.** ``y`` must have even length: the first half are positions
  ``q``, the second half the matching velocities/momenta ``v``. ``fun(t, y)``
  returns ``[dq/dt, dv/dt]`` exactly as you would write it for solve_ivp.
* **Separable system.** Leapfrog is only symplectic/second-order when
  ``dq/dt`` depends on ``v`` (and t) only and ``dv/dt`` depends on ``q`` (and
  t) only -- e.g. ``H = T(p) + V(q)``. Velocity-dependent forces (drag,
  magnetic fields) silently lose those properties.
* ``events`` is not supported.

Output at ``t_eval`` points that fall between steps, and ``dense_output``, use
cubic Hermite interpolation (error O(dt^4), below the method's O(dt^2)).
"""

import warnings

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import OptimizeResult

__all__ = ["leapfrog_ivp"]


class OdeResult(OptimizeResult):
    """Same container type solve_ivp returns (attribute + dict access)."""


class LeapfrogSolution:
    """Continuous solution, called like solve_ivp's ``OdeSolution``."""

    def __init__(self, ts, ys, dys):
        order = np.argsort(ts)  # spline needs increasing x (backward runs)
        self.ts = np.asarray(ts)
        self.t_min, self.t_max = self.ts.min(), self.ts.max()
        self._spline = CubicHermiteSpline(
            self.ts[order], np.asarray(ys)[order], np.asarray(dys)[order], axis=0
        )

    def __call__(self, t):
        out = self._spline(t)
        # OdeSolution returns (n,) for scalar t and (n, len(t)) for arrays.
        return out if np.ndim(t) == 0 else out.T


def _hermite(t0, t1, y0, y1, d0, d1, t):
    """Cubic Hermite interpolation on one step, for an array of times t."""
    h = t1 - t0
    s = ((np.asarray(t) - t0) / h)[:, None]
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * y0 + (s3 - 2 * s2 + s) * h * d0
            + (-2 * s3 + 3 * s2) * y1 + (s3 - s2) * h * d1)


def leapfrog_ivp(fun, t_span, y0, method="Leapfrog", t_eval=None,
                 dense_output=False, events=None, vectorized=False, args=None,
                 dt=None, **options):
    """Solve an initial value problem with the leapfrog method.

    Parameters match ``scipy.integrate.solve_ivp``; see the module docstring
    for the leapfrog-specific requirements. The only new parameter is

    dt : float
        Step size (sign is ignored; the direction comes from ``t_span``).

    Returns an ``OdeResult`` with the same fields as solve_ivp: ``t``, ``y``
    (shape ``(n, n_points)``), ``sol``, ``t_events``, ``y_events``, ``nfev``,
    ``njev``, ``nlu``, ``status``, ``message``, ``success``.
    """
    # ---- argument handling ------------------------------------------------
    if method not in ("Leapfrog", "leapfrog"):
        warnings.warn(f"method={method!r} ignored; leapfrog_ivp always uses leapfrog.")
    if events is not None:
        raise NotImplementedError("events are not supported by leapfrog_ivp.")
    if dt is None:
        dt = options.pop("max_step", None)
    else:
        options.pop("max_step", None)
    if options:
        warnings.warn("The following arguments have no effect for the leapfrog "
                      f"integrator: {', '.join(sorted(options))}.")
    if dt is None or not np.isfinite(dt) or dt == 0:
        raise ValueError("Leapfrog is a fixed-step method: pass a finite, "
                         "nonzero step size via dt=... (or max_step=...).")

    if args is not None:
        try:
            _ = [*args]
        except TypeError:
            raise TypeError("args should be a tuple (as in solve_ivp), "
                            "e.g. args=(k,) for a single extra argument.")
        user_fun = fun
        fun = lambda t, y, _f=user_fun: _f(t, y, *args)

    t0, tf = map(float, t_span)
    y0 = np.asarray(y0, dtype=float)
    if y0.ndim != 1 or y0.size % 2:
        raise ValueError("y0 must be 1-D with even length: positions first, "
                         "then the matching velocities/momenta.")
    n = y0.size // 2

    nfev = 0

    def f(t, y):
        nonlocal nfev
        nfev += 1
        out = np.asarray(fun(t, y), dtype=float).reshape(-1)
        if out.size != y0.size:
            raise ValueError(f"fun returned {out.size} values, expected {y0.size}.")
        return out

    T = tf - t0
    direction = np.sign(T) if T != 0 else 1.0
    n_steps = 0 if T == 0 else int(np.ceil(abs(T) / abs(dt) - 1e-12))
    h = T / n_steps if n_steps else 0.0

    if t_eval is not None:
        t_eval = np.asarray(t_eval, dtype=float)
        if t_eval.ndim != 1:
            raise ValueError("t_eval must be 1-dimensional.")
        lo, hi = min(t0, tf), max(t0, tf)
        if np.any(t_eval < lo) or np.any(t_eval > hi):
            raise ValueError("Values in t_eval are not within t_span.")
        if np.any(direction * np.diff(t_eval) < 0):
            raise ValueError("Values in t_eval are not properly sorted.")
        y_eval = np.empty((t_eval.size, y0.size))
        i_eval = 0

    # ---- integration ------------------------------------------------------
    q, v = y0[:n].copy(), y0[n:].copy()
    d = f(t0, y0)            # full derivative at the synchronised point
    a = d[n:]
    t = t0

    store = t_eval is None or dense_output
    if store:
        ts, ys, dys = [t0], [y0.copy()], [d.copy()]

    if t_eval is not None:   # points sitting exactly at t0 (incl. T == 0)
        while i_eval < t_eval.size and t_eval[i_eval] == t0:
            y_eval[i_eval] = y0
            i_eval += 1

    for k in range(1, n_steps + 1):
        t_new = tf if k == n_steps else t0 + k * h   # no drift accumulation
        v_half = v + 0.5 * h * a                                   # kick
        q_new = q + h * f(t + 0.5 * h, np.concatenate((q, v_half)))[:n]  # drift
        a_new = f(t_new, np.concatenate((q_new, v_half)))[n:]      # a(q) only
        v_new = v_half + 0.5 * h * a_new                           # kick
        y_new = np.concatenate((q_new, v_new))

        # Derivatives at both ends of the step, only when interpolation needs
        # them (dq/dt at the synced velocity costs one extra call).
        need_d = dense_output or (
            t_eval is not None and i_eval < t_eval.size
            and direction * (t_eval[i_eval] - t_new) <= 0)
        d_new = None
        if need_d:
            if d is None:
                d = np.concatenate((f(t, np.concatenate((q, v)))[:n], a))
            d_new = np.concatenate((f(t_new, y_new)[:n], a_new))

        if t_eval is not None:
            j = i_eval
            while j < t_eval.size and direction * (t_eval[j] - t_new) <= 0:
                j += 1
            if j > i_eval:
                y_eval[i_eval:j] = _hermite(t, t_new, np.concatenate((q, v)),
                                            y_new, d, d_new, t_eval[i_eval:j])
                i_eval = j

        if store:
            ts.append(t_new)
            ys.append(y_new)
            if dense_output:
                dys.append(d_new)

        q, v, a, t, d = q_new, v_new, a_new, t_new, d_new

    # ---- package result ---------------------------------------------------
    if t_eval is None:
        t_out, y_out = np.array(ts), np.array(ys).T
    else:
        t_out, y_out = t_eval, y_eval.T

    sol = None
    if dense_output:
        sol = LeapfrogSolution(ts, ys, dys) if n_steps else None

    return OdeResult(
        t=t_out, y=y_out, sol=sol, t_events=None, y_events=None,
        nfev=nfev, njev=0, nlu=0, status=0,
        message="The solver successfully reached the end of the integration interval.",
        success=True,
    )
