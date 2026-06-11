"""Two-equation bistable Itô SDE for Dansgaard-Oeschger transitions (Melcher et al. 2025)."""

from __future__ import annotations

import numpy as np

from ..core.pbmodel import PBModel

__all__ = ['BistableModel']


class BistableModel(PBModel):
    """Two-equation bistable Itô SDE for stochastic Dansgaard-Oeschger transitions.

    Models the meridional buoyancy gradient Δb and buoyancy flux B as a coupled
    stochastic system that switches between stadial (weak AMOC) and interstadial
    (strong AMOC) states:

        d(db)/dt = -B - |q0 + q1*(db - b0)| * (db - b0)  +  sigma * dW
        dB/dt    = (db + alpha*B - gamma) / tau             +  sigma * dW

    Parameters
    ----------
    forcing : pb.core.Forcing or None
        Not used in the standard formulation; reserved for future extension.
        Default is None.
    var_name : str
        Label for model output. Default is 'bistable'.
    sigma : float
        Noise amplitude applied to both state variables. Range [0.15, 0.4].
        Default is 0.2.
    gamma : float or callable or pb.core.Forcing
        External forcing proportional to atmospheric CO2. Bistable behaviour
        occurs near γ ≈ 1.5; range [0.8, 3.2]. If callable, must follow the
        signature contract in ``contracts/signal_model_contract.md``:
        ``(t)``, ``(t, state)``, or ``(t, state, model)`` with the first
        argument named ``t`` or ``time``. Default is 1.5.
    alpha : float or callable or pb.core.Forcing
        Southern Ocean AABW coupling; controls the asymmetry between stadial
        and interstadial durations. Range [-1.0, 0.0]. If callable, must follow
        the same signature contract as gamma. Default is 0.0.

    Notes
    -----
    The physical constants ``b0``, ``q0``, ``q1``, and ``tau`` are calibrated
    from NGRIP data (Melcher et al. 2025) and are fixed class-level attributes.
    Do not place them in ``param_values`` or expose them as constructor arguments
    unless refitting the model to new data.

    ``sigma``, ``gamma``, and ``alpha`` are registered in ``param_values`` and
    are therefore time-vary-able through ``get_param_value``.

    This model sets ``uses_post_history = True``: state variables are derived
    from the full solved trajectory rather than accumulated step-by-step.
    Integrate with ``method='euler_maruyama'`` and pass ``random_seed`` inside
    ``kwargs`` for reproducible stochastic paths.

    See also
    --------
    pb.core.PBModel : Base class.
    paleobeasts.utils.synthetic_series.generate_bistable_series : Convenience
        function that wraps this model and returns a pyleoclim Series.

    Examples
    --------
    .. code-block:: python

        from paleobeasts.signal_models.bistable import BistableModel

        model = BistableModel(sigma=0.2, gamma=1.5, alpha=-0.4)
        output = model.integrate(
            t_span=(0, 599.88), y0=[1.0, 0.0],
            method='euler_maruyama', dt=0.12,
            kwargs={'random_seed': 42}
        )

    References
    ----------
    Melcher et al. (2025), Clim. Past, 21, 115-132.
    https://cp.copernicus.org/articles/21/115/2025/
    """

    # Physical constants calibrated from NGRIP (Melcher et al. 2025).
    # Do not change unless refitting the model to new data.
    b0  =  0.625
    q0  = -9.0
    q1  = 12.0
    tau =  0.902

    uses_post_history = True

    def __init__(self, forcing=None, var_name='bistable', sigma=0.2, gamma=1.5,
                 alpha=0.0, state_variables=None, diagnostic_variables=None,
                 *args, **kwargs):
        if state_variables is None:
            state_variables = ['db', 'B']
        if diagnostic_variables is None:
            diagnostic_variables = []

        super().__init__(forcing, var_name, state_variables=state_variables,
                         diagnostic_variables=diagnostic_variables, *args, **kwargs)

        self.sigma = sigma
        self.gamma = gamma
        self.alpha = alpha
        self.param_values = {
            'sigma': sigma,
            'gamma': gamma,
            'alpha': alpha,
        }
        self.params = ()

    def dydt(self, t, y):
        """Evaluate the deterministic drift of the bistable SDE at time t and state y.

        Called by the solver at each timestep. Because this model sets
        ``uses_post_history = True``, state is not accumulated here as a
        side effect.

        Parameters
        ----------
        t : float
            Current time.
        y : array-like
            Current state vector [db, B].

        Returns
        -------
        dydt : list of float
            Time-derivatives [d(db)/dt, dB/dt].
        """
        gamma = float(self.get_param_value('gamma', t, y))
        alpha = float(self.get_param_value('alpha', t, y))
        db, B = float(y[0]), float(y[1])
        ddb = -B - np.abs(self.q0 + self.q1 * (db - self.b0)) * (db - self.b0)
        dB  = (db + alpha * B - gamma) / self.tau
        return [ddb, dB]

    def sde_noise(self, t, y):
        """Return the diffusion coefficient vector at time t and state y.

        Called by the Euler-Maruyama solver to scale the Wiener increments.
        Applies a uniform noise amplitude sigma to both state variables.

        Parameters
        ----------
        t : float
            Current time.
        y : array-like
            Current state vector [db, B].

        Returns
        -------
        diffusion : ndarray of shape (2,)
            Diffusion coefficient for each state variable.
        """
        sigma = float(self.get_param_value('sigma', t, y))
        return sigma * np.ones(2)

    @staticmethod
    def compute_stability_thresholds(alpha):
        """Compute stadial and interstadial thresholds via Jacobian stability analysis.

        Parameters
        ----------
        alpha : float or array-like
            Southern Ocean AABW coupling parameter. The mean is taken if an
            array is passed (the stadial threshold shifts by less than 0.05
            units across the full alpha range, so the mean is a good
            approximation).

        Returns
        -------
        stadial_threshold : float
            db drops below this → stadial state (1).
        interstadial_threshold : float
            db rises above this → interstadial state (0).

        Notes
        -----
        The lower threshold is the bifurcation point where trace(J) = 0
        (Eq. 7, Melcher et al. 2025):

            b_low = b0 + (-q0 - alpha/tau) / (2*q1)

        The upper threshold is the non-differentiable point of the drift:

            b_nd = b0 - q0/q1

        which is independent of alpha.
        """
        alpha_val = float(np.mean(alpha)) if hasattr(alpha, '__len__') else float(alpha)
        stadial = (BistableModel.b0
                   + (-BistableModel.q0 - alpha_val / BistableModel.tau)
                   / (2.0 * BistableModel.q1))
        interstadial = BistableModel.b0 - BistableModel.q0 / BistableModel.q1
        return stadial, interstadial
