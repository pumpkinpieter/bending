#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 22 00:51:36 2021.  An attempt at implementation going to
scipy when necessary.

@author: pv
"""
import scipy.special as sp
import numpy as np
from scipy.special import gamma


def Bessel_small_inputs_scipy(nu, z, tol=1e-20, maxiter=10000):
    """Compute Bessel functions of both kinds with complex order nu and\
    complex input z.

    Based on Froebenius method solution of Bessel equation, which yields\
    series solution. Here we calculate series up to term k.  This is\
    numerically unstable for all but moderately sized values of z and nu.

    Inputs
    ------
    nu: complex
        Order of desired Bessel functions.

    z: complex
        Argument of Bessel functions.

    tol: optional float
        Tolerance for stopping algorithm.

    maxiter: optional int
        Maximum iterations for algorithm.

    Returns
    -------
    J, Y, H1, H2: complex
        Bessel and Hankel functions of first and second kinds of order nu\
        evaluated at z.
    """
    # Check we are in good z range
    z = np.array(z)
    try:
        len(z)
        z = np.array(z)
        single_z = False

    except TypeError:
        single_z = True
        z = np.array([z])

    if np.any(np.abs(z) > 15):
        raise ValueError("Input magnitude must be less than 15.  Use\
 Bessel_large_inputs.")

    if np.min(z) < 1e-17:
        raise ValueError("Can't put in non-positive z values.")

    # Check if order is real. If so use scipy.
    try:
        len(nu)
        nu = np.array(nu, dtype=np.complex128)
        single_nu = False

    except TypeError:
        single_nu = True
        nu = np.array([nu], dtype=np.complex128)

    if single_nu and single_z:
        raise NotImplementedError("Can't enter arrays for both nu and z.")

    scipy_nus = np.where(np.abs(nu.imag) < 1e-17)
    complex_nus = np.where(np.abs(nu.imag) >= 1e-17)

    Nu = nu[complex_nus]
    scipy_Nu = nu[scipy_nus].real

    if len(Nu) > 0 and not single_nu:  # if we have complex nus, do algorithm

        # Set up memory for sums for +nu and -nu and derivatives
        J_plus = np.zeros_like(Nu)
        J_minus = np.zeros_like(Nu)

        J_prime_plus = np.zeros_like(Nu)
        J_prime_minus = np.zeros_like(Nu)

        # Set up factor for derivative term
        e = (Nu/2 + 1)

        # Set up base terms for plus and minus nu
        old_term_plus = np.zeros_like(Nu)
        new_term_plus = 1 / gamma(Nu + 1) * (z/2) ** Nu

        old_term_minus = np.zeros_like(Nu)
        new_term_minus = 1 / gamma(-Nu + 1) * (z/2) ** (-Nu)

        # Find max difference between old and new
        d_p = np.abs(new_term_plus - old_term_plus)
        d_m = np.abs(new_term_minus - old_term_minus)
        d = max(np.max(d_m), np.max(d_p))

        # Add plus and minus terms to sums
        J_plus += new_term_plus
        J_minus += new_term_minus

        # For derivatives
        J_prime_plus += 1
        J_prime_minus += 1

        old_term_plus = new_term_plus
        old_term_minus = new_term_minus

        m = 1

        while np.sum(d) > tol:

            if m > maxiter:
                print("Maximum iterations exceeded without convergence.")
                break

            new_term_plus = old_term_plus * \
                (-1 / (m * (Nu + m)) * (z / 2) ** 2)
            new_term_minus = old_term_minus * \
                (-1 / (m * (-Nu + m)) * (z / 2) ** 2)

            d_p = np.abs(new_term_plus - old_term_plus)
            d_m = np.abs(new_term_minus - old_term_minus)
            d = max(np.max(d_m), np.max(d_p))

            J_plus += new_term_plus
            J_minus += new_term_minus

            old_term_plus = new_term_plus
            old_term_minus = new_term_minus

            m += 1

    if len(Nu) > 0 and single_nu:  # if we have complex nus, do algorithm

        # Set up memory for sums for +nu and -nu and derivatives
        J_plus = np.zeros_like(z)
        J_minus = np.zeros_like(z)

        J_prime_plus = np.zeros_like(z)
        J_prime_minus = np.zeros_like(z)

        # Set up factor for derivative term
        # e = (Nu/2 + 1)

        # Set up base terms for plus and minus nu
        old_term_plus = np.zeros_like(z)
        new_term_plus = 1 / gamma(Nu + 1) * (z/2) ** Nu

        old_term_minus = np.zeros_like(z)
        new_term_minus = 1 / gamma(-Nu + 1) * (z/2) ** (-Nu)

        # Find max difference between old and new
        d_p = np.abs(new_term_plus - old_term_plus)
        d_m = np.abs(new_term_minus - old_term_minus)
        d = max(np.max(d_m), np.max(d_p))

        # Add plus and minus terms to sums
        J_plus += new_term_plus
        J_minus += new_term_minus

        # For derivatives, we add different things based on if z=0.
        J_prime_plus[complex_nus] += 1
        J_prime_minus[complex_nus] += 1

        old_term_plus = new_term_plus
        old_term_minus = new_term_minus

        m = 1
        while np.sum(d) > tol:

            if m > maxiter:
                print("Maximum iterations exceeded without convergence.")
                break

            new_term_plus = old_term_plus * \
                (-1 / (m * (Nu + m)) * (z / 2) ** 2)
            new_term_minus = old_term_minus * \
                (-1 / (m * (-Nu + m)) * (z / 2) ** 2)

            d_p = np.abs(new_term_plus - old_term_plus)
            d_m = np.abs(new_term_minus - old_term_minus)
            d = max(np.max(d_m), np.max(d_p))

            J_plus += new_term_plus
            J_minus += new_term_minus

            old_term_plus = new_term_plus
            old_term_minus = new_term_minus

            m += 1

    # Create final arrays
    if not single_nu:
        J = np.zeros_like(nu)
        J_m = np.zeros_like(nu)
        Y = np.zeros_like(nu)

        # Jp = np.zeros_like(nu)
        # Yp = np.zeros_like(nu)

        # Apply scipy
        J[scipy_nus] = sp.jv(scipy_Nu, z)
        J_m[scipy_nus] = sp.jv(-scipy_Nu, z)
        Y[scipy_nus] = sp.yv(scipy_Nu, z)

        # Apply our results
        if len(Nu) > 0:
            J[complex_nus] = J_plus
            J_m[complex_nus] = J_minus
            Y[complex_nus] = (J_plus * np.cos(Nu * np.pi) -
                              J_minus) / np.sin(Nu * np.pi)
    if single_nu:
        if len(Nu) > 0:
            J = J_plus
            Y = (J_plus * np.cos(Nu * np.pi) -
                 J_minus) / np.sin(Nu * np.pi)

        # Jp = np.zeros_like(z)
        # Yp = np.zeros_like(z)

        else:
            # Apply scipy
            J = sp.jv(scipy_Nu, z)
            Y = sp.yv(scipy_Nu, z)

    H1 = J + 1j * Y
    H2 = J - 1j * Y

    C = {'J': J, 'Y': Y, 'H1': H1, 'H2': H2}

    return C
