#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Synthetic bistable climate series generator.

Provides tools for producing synthetic Dansgaard-Oeschger event time series
from the two-equation bistable SDE model of Melcher et al. (2025).
Useful for testing transition-detection methods with known ground truth.

References
----------
Melcher et al. (2025), Clim. Past, 21, 115-132.
https://cp.copernicus.org/articles/21/115/2025/
"""

import numpy as np
import torch
from torch import nn
import torchsde
import pyleoclim as pyleo

__all__ = ['generate_bistable_series', 'compute_stability_thresholds', 'classify_bistable_states']

# --------------------------------------------------------------------------
# Physical constants — calibrated from NGRIP data (Melcher et al. 2025)
# Do not change these unless you are refitting the model to new data.
# --------------------------------------------------------------------------
b0  =  0.625   # non-dimensional buoyancy offset
q0  = -9.0     # baseline buoyancy transport coefficient
q1  = 12.0     # salt-advection feedback strength
tau =  0.902   # slow-equation relaxation timescale

def compute_stability_thresholds(alpha, tau, b0, q0, q1):
    """Compute stadial/interstadial thresholds via Jacobian stability analysis.

    Parameters
    ----------
    alpha : float
        Southern Ocean AABW coupling parameter; range [-1, 0].
    tau, b0, q0, q1 : float
        Physical constants calibrated from NGRIP (Melcher et al. 2025).

    Returns
    -------
    stadial_threshold : float
        b drops below this → stadial state (1).
    interstadial_threshold : float
        b rises above this → interstadial state (0).

    Notes
    -----
    The lower threshold is the bifurcation point where trace(J) = 0 (Eq. 7,
    Melcher et al. 2025): b_low = b0 + (-q0 - α/τ) / (2·q1).
    The upper threshold is the non-differentiable point of the drift
    b_nd = b0 - q0/q1 ≈ 1.375, independent of alpha.
    """
    # Lower: bifurcation point where trace(J) = 0
    stadial_threshold = b0 + (-q0 - alpha / tau) / (2.0 * q1)

    # Upper: non-differentiable point of the drift (independent of alpha)
    interstadial_threshold = b0 - q0 / q1

    return stadial_threshold, interstadial_threshold


class _BistableSDE(nn.Module):
    """Two-equation bistable Itô SDE from Melcher et al. (2025).

    State: y[0] = Δb (meridional buoyancy gradient), y[1] = B (buoyancy flux).
    Supports fixed (scalar) or time-varying (array of length n_steps) gamma and alpha.
    Diagonal noise; sigma is applied uniformly to both state variables.
    """

    noise_type = 'diagonal'
    sde_type   = 'ito'

    def __init__(self, sigma, gamma, alpha, dt=None, n_steps=None):
        super().__init__()
        self.sigma   = sigma
        self.dt      = dt
        self.n_steps = n_steps

        # Detect whether parameters are time-varying (arrays) or fixed (scalars)
        gamma_arr = hasattr(gamma, '__len__')
        alpha_arr = hasattr(alpha, '__len__')

        if gamma_arr or alpha_arr:
            self._time_varying = True
            self._gamma = torch.tensor(np.asarray(gamma), dtype=torch.float64)
            self._alpha = torch.tensor(np.asarray(alpha), dtype=torch.float64)
        else:
            self._time_varying = False
            self._gamma = gamma
            self._alpha = alpha

    def _lookup(self, t):
        """Return (gamma, alpha) at time t by array index or as fixed scalars."""
        if self._time_varying:
            t_val = t.item() if torch.is_tensor(t) else float(t)
            idx = min(int(t_val / self.dt), self.n_steps - 1)
            return float(self._gamma[idx]), float(self._alpha[idx])
        return self._gamma, self._alpha

    def f(self, t, y):
        """Evaluate the deterministic drift of the bistable SDE at time t and state y."""
        gamma, alpha = self._lookup(t)
        y0 = -y[1] - torch.abs(q0 + q1 * (y[0] - b0)) * (y[0] - b0)
        y1 = (y[0] + alpha * y[1] - gamma) / tau
        return torch.stack([y0, y1])

    def g(self, t, y):
        """Return the diffusion coefficient; torchsde scales this by dW internally."""
        return self.sigma * torch.ones_like(y)


def _classify_states(y, stadial_threshold, interstadial_threshold):
    """Classify each time step as stadial (1) or interstadial (0) with hysteresis.

    Parameters
    ----------
    y : torch.Tensor
        Primary state variable Δb with shape (n_steps,).
    stadial_threshold : float
        y0 below this triggers a transition to stadial.
    interstadial_threshold : float
        y0 above this triggers a transition to interstadial.

    Returns
    -------
    states : numpy.ndarray
        Binary array: 1 = stadial (cold), 0 = interstadial (warm).

    Notes
    -----
    Hysteresis prevents rapid flickering: the state is held until y clearly
    crosses into the opposing regime.
    """
    states = torch.zeros_like(y)
    flag   = torch.tensor(0.0)

    for i in range(y.shape[0]):
        flag = torch.where(y[i] < stadial_threshold,      torch.ones_like(flag),  flag)
        flag = torch.where(y[i] > interstadial_threshold, torch.zeros_like(flag), flag)
        states[i] = flag

    return states.numpy()


def generate_bistable_series(n_steps=5000, dt=0.12, sigma=0.2, gamma=1.5,
                              alpha=0.0, seed=None, return_states=False,
                              time_unit='kyr BP', value_unit='proxy units',
                              label=None):
    """Generate a synthetic bistable DO-event time series from the Melcher et al. (2025) SDE.

    Integrates a two-equation Itô SDE in which the meridional buoyancy gradient Δb
    switches stochastically between stadial (weak AMOC) and interstadial (strong AMOC)
    states. Both gamma and alpha may be scalar (fixed) or array-like (time-varying).

    Parameters
    ----------
    n_steps : int
        Number of integration steps. Default is 5000.
    dt : float
        Time step in time_unit. Default is 0.12 (≈ 120 yr when time_unit='kyr BP').
    sigma : float
        Noise amplitude applied to both state variables; range [0.15, 0.4]. Default is 0.2.
    gamma : float or array-like of shape (n_steps,)
        External forcing proportional to atmospheric CO2. Bistable near γ ≈ 1.5;
        range [0.8, 3.2]. Default is 1.5.
    alpha : float or array-like of shape (n_steps,)
        Southern Ocean AABW coupling; controls stadial/interstadial duration asymmetry.
        Range [-1.0, 0.0]. Default is 0.0 (symmetric durations).
    seed : int, optional
        Entropy for torchsde.BrownianInterval; None gives a different path each run.
        Default is None.
    return_states : bool
        If True, also return the binary state classification array. Default is False.
    time_unit : str
        Time axis label. Default is 'kyr BP'.
    value_unit : str
        Value axis label. Default is 'proxy units'.
    label : str, optional
        Series label; auto-generated from sigma, gamma, alpha if None.

    Returns
    -------
    ts : pyleoclim.Series
        Synthetic Δb time series with n_events, waiting_times, and states attributes.
    states : numpy.ndarray
        Only returned when return_states=True. Binary array: 1 = stadial, 0 = interstadial.

    See also
    --------
    compute_stability_thresholds : Threshold computation used internally for state classification.
    classify_bistable_states : Re-classify ts.value after adding noise.

    Examples
    --------
    .. code-block:: python

        from paleobeasts.utils.synthetic_series import generate_bistable_series

        ts, states = generate_bistable_series(
            n_steps=5000, sigma=0.2, gamma=1.5, alpha=-0.4, seed=42, return_states=True
        )
        ts.plot()

    References
    ----------
    Melcher et al. (2025), Clim. Past, 21, 115-132.
    https://cp.copernicus.org/articles/21/115/2025/
    """
    # --- Validate and broadcast time-varying inputs ---
    gamma_is_array = hasattr(gamma, '__len__')
    alpha_is_array = hasattr(alpha, '__len__')

    if gamma_is_array or alpha_is_array:
        if not gamma_is_array:
            gamma = np.full(n_steps, float(gamma))
        if not alpha_is_array:
            alpha = np.full(n_steps, float(alpha))
        gamma = np.asarray(gamma, dtype=float)
        alpha = np.asarray(alpha, dtype=float)
        if len(gamma) != n_steps:
            raise ValueError(
                f'gamma array length {len(gamma)} must equal n_steps={n_steps}.'
            )
        if len(alpha) != n_steps:
            raise ValueError(
                f'alpha array length {len(alpha)} must equal n_steps={n_steps}.'
            )

    sde = _BistableSDE(sigma=sigma, gamma=gamma, alpha=alpha, dt=dt, n_steps=n_steps)

    ts_points = torch.linspace(0, (n_steps - 1) * dt, n_steps, dtype=torch.float64)

    # Initial condition: start in stadial state (as in Melcher et al. 2025)
    y0 = torch.tensor([[1.0], [0.0]], dtype=torch.float64)

    # torchsde generates Wiener paths via BrownianInterval, which seeds itself
    # from np.random.randint when no entropy is given — torch.manual_seed has
    # no effect on it. Pass entropy explicitly to get reproducible paths.
    bm = torchsde.BrownianInterval(
        t0=ts_points[0],
        t1=ts_points[-1],
        size=(2, 1),
        dtype=torch.float64,
        levy_area_approximation='space-time',  # required for method='srk'
        entropy=seed,                           # None → random (default behaviour)
    )

    with torch.no_grad():
        pred = torchsde.sdeint(sde, y0, ts_points, bm=bm, method='srk', adaptive=False, dt=dt)

    # pred shape: (n_steps, 2, 1) — take primary variable y0
    y_primary = pred[:, 0, 0]

    # For time-varying alpha use the mean to compute fixed thresholds.
    # The stadial threshold shifts slowly with alpha (< 0.05 units across
    # the full alpha range) so the mean is a good approximation.
    alpha_for_thresh = float(np.mean(alpha)) if hasattr(alpha, '__len__') else alpha
    stadial_threshold, interstadial_threshold = compute_stability_thresholds(
        alpha=alpha_for_thresh, tau=tau, b0=b0, q0=q0, q1=q1
    )
    states = _classify_states(y_primary, stadial_threshold, interstadial_threshold)

    if label is None:
        if hasattr(gamma, '__len__'):
            label = f'Synthetic DO series (σ={sigma}, γ=time-varying, α=time-varying)'
        else:
            label = f'Synthetic DO series (σ={sigma}, γ={gamma}, α={alpha})'

    series = pyleo.Series(
        time=ts_points.numpy(),
        value=y_primary.numpy(),
        time_unit=time_unit,
        value_unit=value_unit,
        label=label,
    )

    # Attach DO event statistics: stadial(1)→interstadial(0) transition = DO onset
    time_arr  = ts_points.numpy()
    onset_idx = np.where(np.diff(states) == -1)[0]
    series.n_events     = len(onset_idx)
    series.waiting_times = np.diff(time_arr[onset_idx]) if len(onset_idx) > 1 else np.array([])
    series.states        = states

    if return_states:
        return series, states
    return series


def classify_bistable_states(signal, alpha):
    """Classify a Δb signal into stadial (1) / interstadial (0) states.

    Parameters
    ----------
    signal : numpy.ndarray
        Δb signal values to classify (e.g. ts.value after adding noise).
    alpha : float or array-like
        Alpha used to generate the series; the mean is taken if an array is passed.

    Returns
    -------
    states : numpy.ndarray
        Binary array: 1 = stadial (cold), 0 = interstadial (warm).

    Notes
    -----
    Useful for re-classifying after noise has been added without re-running the SDE.
    Uses the same threshold logic as generate_bistable_series.
    """
    alpha_for_thresh = float(np.mean(alpha)) if hasattr(alpha, '__len__') else alpha
    stadial_thresh, interstadial_thresh = compute_stability_thresholds(
        alpha=alpha_for_thresh, tau=tau, b0=b0, q0=q0, q1=q1
    )
    return _classify_states(torch.tensor(signal), stadial_thresh, interstadial_thresh)
