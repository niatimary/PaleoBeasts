"""Synthetic bistable climate series generator.

Provides tools for producing synthetic Dansgaard-Oeschger event time series
from the BistableModel SDE. Useful for testing transition-detection methods
with known ground truth.

References
----------
Melcher et al. (2025), Clim. Past, 21, 115-132.
https://cp.copernicus.org/articles/21/115/2025/
"""

import numpy as np
import pyleoclim as pyleo

from ..signal_models.bistable import BistableModel

__all__ = ['generate_bistable_series', 'classify_bistable_states']


def _classify_states(db, stadial_threshold, interstadial_threshold):
    """Classify each time step as stadial (1) or interstadial (0) with hysteresis.

    Parameters
    ----------
    db : array-like
        Primary state variable Δb time series.
    stadial_threshold : float
        db drops below this → transition to stadial state.
    interstadial_threshold : float
        db rises above this → transition to interstadial state.

    Returns
    -------
    states : ndarray
        Binary array: 1 = stadial (cold), 0 = interstadial (warm).

    Notes
    -----
    Hysteresis prevents rapid flickering: the state is held until db clearly
    crosses into the opposing regime.
    """
    db = np.asarray(db, dtype=float)
    states = np.zeros(len(db))
    flag = 0
    for i in range(len(db)):
        if db[i] < stadial_threshold:
            flag = 1
        elif db[i] > interstadial_threshold:
            flag = 0
        states[i] = flag
    return states


def generate_bistable_series(n_steps=5000, dt=0.12, sigma=0.2, gamma=1.5,
                              alpha=0.0, seed=None, return_states=False,
                              time_unit='kyr BP', value_unit='proxy units',
                              label=None):
    """Generate a synthetic bistable DO-event time series using BistableModel.

    Integrates the two-equation Melcher et al. (2025) SDE with the
    Euler-Maruyama method and returns the primary state variable Δb as a
    pyleoclim Series with DO event statistics attached.

    Parameters
    ----------
    n_steps : int
        Number of integration steps. Default is 5000.
    dt : float
        Time step in time_unit. Default is 0.12 (≈ 120 yr when
        time_unit='kyr BP').
    sigma : float
        Noise amplitude applied to both state variables; range [0.15, 0.4].
        Default is 0.2.
    gamma : float or array-like of shape (n_steps,)
        External forcing proportional to atmospheric CO2. Bistable behaviour
        near γ ≈ 1.5; range [0.8, 3.2]. Default is 1.5.
    alpha : float or array-like of shape (n_steps,)
        Southern Ocean AABW coupling; range [-1.0, 0.0]. Default is 0.0.
    seed : int or None
        Random seed for reproducibility. None gives a different path each run.
        Default is None.
    return_states : bool
        If True, also return the binary state classification array.
        Default is False.
    time_unit : str
        Time axis label. Default is 'kyr BP'.
    value_unit : str
        Value axis label. Default is 'proxy units'.
    label : str or None
        Series label; auto-generated from sigma, gamma, alpha if None.
        Default is None.

    Returns
    -------
    ts : pyleoclim.Series
        Synthetic Δb time series. Carries the additional attributes
        ``n_events``, ``waiting_times``, ``states``,
        ``stadial_threshold``, and ``interstadial_threshold``.
    states : ndarray
        Only returned when return_states=True. Binary array:
        1 = stadial (cold), 0 = interstadial (warm).

    See also
    --------
    BistableModel : The underlying signal model.
    classify_bistable_states : Re-classify a Δb signal post-hoc.

    Examples
    --------
    .. code-block:: python

        from paleobeasts.utils.synthetic_series import generate_bistable_series

        ts, states = generate_bistable_series(
            n_steps=5000, sigma=0.2, gamma=1.5, alpha=-0.4,
            seed=42, return_states=True
        )
        ts.plot()
    """
    t_arr = np.linspace(0.0, (n_steps - 1) * dt, n_steps)

    gamma_is_array = hasattr(gamma, '__len__')
    alpha_is_array = hasattr(alpha, '__len__')

    if gamma_is_array:
        gamma_arr = np.asarray(gamma, dtype=float)
        if len(gamma_arr) != n_steps:
            raise ValueError(
                f'gamma array length {len(gamma_arr)} must equal n_steps={n_steps}.'
            )
        gamma_param = lambda t: np.interp(t, t_arr, gamma_arr)
    else:
        gamma_param = float(gamma)

    if alpha_is_array:
        alpha_arr = np.asarray(alpha, dtype=float)
        if len(alpha_arr) != n_steps:
            raise ValueError(
                f'alpha array length {len(alpha_arr)} must equal n_steps={n_steps}.'
            )
        alpha_param = lambda t: np.interp(t, t_arr, alpha_arr)
    else:
        alpha_param = float(alpha)

    model = BistableModel(sigma=sigma, gamma=gamma_param, alpha=alpha_param)

    output = model.integrate(
        t_span=(float(t_arr[0]), float(t_arr[-1])),
        y0=[1.0, 0.0],
        method='euler_maruyama',
        dt=dt / 10,
        kwargs={'random_seed': seed, 'si': dt},
    )

    db_vals   = np.asarray(output.state_variables['db'], dtype=float)
    time_vals = np.asarray(output.time, dtype=float)

    alpha_for_thresh = alpha_arr if alpha_is_array else alpha
    stadial_thresh, interstadial_thresh = BistableModel.compute_stability_thresholds(
        alpha_for_thresh
    )
    states = _classify_states(db_vals, stadial_thresh, interstadial_thresh)

    if label is None:
        if gamma_is_array or alpha_is_array:
            label = f'Synthetic DO series (σ={sigma}, γ=time-varying, α=time-varying)'
        else:
            label = f'Synthetic DO series (σ={sigma}, γ={gamma}, α={alpha})'

    series = pyleo.Series(
        time=time_vals,
        value=db_vals,
        time_unit=time_unit,
        value_unit=value_unit,
        label=label,
    )

    onset_idx = np.where(np.diff(states) == -1)[0]
    series.n_events               = len(onset_idx)
    series.waiting_times          = (np.diff(time_vals[onset_idx])
                                     if len(onset_idx) > 1 else np.array([]))
    series.states                 = states
    series.stadial_threshold      = stadial_thresh
    series.interstadial_threshold = interstadial_thresh

    if return_states:
        return series, states
    return series


def classify_bistable_states(signal, alpha):
    """Classify a Δb signal into stadial (1) / interstadial (0) states.

    Applies the same hysteresis threshold logic as generate_bistable_series
    without re-running the SDE. Useful for re-classifying after noise has
    been added to the series.

    Parameters
    ----------
    signal : array-like
        Δb signal values to classify (e.g. ts.value after adding noise).
    alpha : float or array-like
        Alpha used to generate the series. The mean is taken if an array
        is passed.

    Returns
    -------
    states : ndarray
        Binary array: 1 = stadial (cold), 0 = interstadial (warm).

    See also
    --------
    generate_bistable_series : Generates the series and classifies states
        in one step.
    BistableModel.compute_stability_thresholds : Threshold computation used
        internally.
    """
    stadial_thresh, interstadial_thresh = BistableModel.compute_stability_thresholds(alpha)
    return _classify_states(np.asarray(signal, dtype=float), stadial_thresh, interstadial_thresh)
