#!/usr/bin/env python
##############################################################################
#
# (c) 2026 Contributors to diffpy.pairdistancemetric.
# All rights reserved.
#
# File coded by: Ran Gu, Andrew Yang and Contributors to the program.
#
# See GitHub contributions for a more detailed list of contributors.
# https://github.com/diffpy/diffpy.pairdistancemetric/graphs/contributors
#
# See LICENSE.rst for license information.
#
##############################################################################
"""Functions to compute and compare the distance list metric."""

import json
import warnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize


def get_approximating_function_parameters_optimized(
    p_norm, pieces: int, sigma, maxiter=2500, ftol=1e-8
):
    """Get the amplitudes A_i and interval cutoffs t_i of the constant
    approximating function for a Gaussian of width sigma. Optimization
    is only done over t_i as A_i can be obtained directly from t_i.
    Sigma scaling.

    Parameters
    ----------
    p_norm: The Lp norm to minimize the difference between the
            approximating function and Gaussian function over.
    pieces: The number of pieces in the approximating function
            (i ranges from 0, 1, ..., N-1).
    sigma: The width of the target Gaussian function.
    maxiter: The maximum number of iterations to use in the
             SLSQP optimization.
    ftol: The ftol used in the SLSQP optimization.

    Returns
    -------
    params: A dictionary of the parameters A_i and t_i and corresponding
            values. This is of the form {"A0": ..., "A{N-1}": ..., "t0": ...,
            "t{N-1}", ...}.
    """
    # Constraints
    N = pieces
    if N < 1:
        raise ValueError("pieces must be an integer >= 1")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if p_norm < 1:
        raise ValueError("p_norm must be >= 1")

    # Check if number of pieces is integer
    if not isinstance(N, (int, np.integer)):
        raise ValueError("pieces must be an integer")

    def objective(ts):
        """Compute the Lp norm difference between the piecewise constant
        function and the Gaussian it is approximating.

        Parameters
        ----------
        param_list: The first N parameters are the aplitudes A_i and the
                    last N are the cutoff boundaries t_i of the constant
                    approximating function.

        Returns
        -------
        error: Lp norm discrepancy between the approximating piecewise
               constant function and the Gaussian.
        """
        # Compute the A_i from t_i
        As = np.zeros(N)
        As[-1] = 2 * np.exp(-ts[-1] ** 2 / 2)

        for i in range(N - 2, -1, -1):
            As[i] = 2 * np.exp(-ts[i] ** 2 / 2) - As[i + 1]

        error = 0.0
        left_cutoff = 0.0
        # Error in each non-zero part of the approximating function
        for i in range(N):
            right_cutoff = ts[i]

            error += quad(
                lambda x: abs(As[i] - np.exp(-(x**2) / 2)) ** p_norm,
                left_cutoff,
                right_cutoff,
            )[0]

            left_cutoff = right_cutoff
        # Error in the zero part of the approximating function
        error += quad(
            lambda x: np.exp(-p_norm * x**2 / 2), left_cutoff, np.inf
        )[0]

        return error

    # Initial guess
    t0 = np.sqrt(2 * np.arange(1, N + 1))

    # Amplitudes are nonnegative, intervals are non-zero
    bounds = [(1e-8, None)] * N

    # Constrain t_{i+1} >= t_i
    constraints = [{"type": "ineq", "fun": lambda ts: np.diff(ts)}]

    # Solve
    result = minimize(
        objective,
        t0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": maxiter, "ftol": ftol},
    )
    if not result.success:
        raise RuntimeError(result.message)
    ts_opt = result.x
    As_opt = np.zeros(N)
    As_opt[-1] = 2 * np.exp(-ts_opt[-1] ** 2 / 2)
    for i in range(N - 2, -1, -1):
        As_opt[i] = 2 * np.exp(-ts_opt[i] ** 2 / 2) - As_opt[i + 1]
    # Scale t_i by sigma
    ts_opt = sigma * result.x

    # Get parameter dictionary
    params = {
        **{f"A{i}": a for i, a in enumerate(As_opt[:N])},
        **{f"t{i}": t for i, t in enumerate(ts_opt[:N])},
    }

    return params


# FIXME: In progress...
def get_approximating_function(
    distance_list,
    p_norm=1,
    pieces=3,
    decay=2,
    sigma=1,
    save_params=True,
    maxiter=2500,
    rtol=1e-6,
    atol=1e-8,
):

    key_order = ["p_norm", "pieces", "decay", "sigma"]
    pieces = round_to_int(pieces, "pieces")

    params = None
    with open("saved_params.json") as fh:
        d_json = json.load(fh)

        query = [p_norm, pieces, decay, sigma]
        match = next(
            (
                entry["params"]
                for entry in d_json
                if np.allclose(
                    [entry["keys"][key] for key in key_order],
                    query,
                    rtol=rtol,
                    atol=atol,
                )
            ),
            None,
        )

    if match is not None:
        params = match
    else:
        pass

        if save_params:
            new_entry = [
                {"keys": {dict(zip(key_order, query))}, "params": params}
            ]
            d_json.update(new_entry)
            with open("saved_params.json", "w") as wf:
                json.dump(d_json, wf, indent=2)


def round_to_int(param, param_name):
    param_rounded = int(np.rint(param))
    if param != param_rounded:
        warnings.warn(
            f"{param_name}={param} is not an integer; "
            f"rounded to {param_rounded}",
            stacklevel=2,
        )
    return param_rounded
