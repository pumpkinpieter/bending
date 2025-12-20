#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 25 11:43:31 2021.

@author: pv
"""
import numpy as np
from scipy.special import gamma


def Bessel_Modified_small_inputs(nu, z, tol=1e-20, maxiter=10000):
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
    # Check if real part of order is integer, if so replace with nearby point.
    nu = np.array(nu, dtype=np.complex128)
    msk = np.logical_and(np.abs(nu.real.astype(int) - nu.real)
                         < 1e-13, np.abs(nu.imag) < 1e-13)
    nu = np.where(msk, nu.real + 1e-9 + nu.imag * 1j, nu)

    z = np.array(z)
    if np.any(np.abs(z) > 15):
        raise ValueError("Input magnitude must be less than 15.  Use\
 Bessel_large_inputs.")

    if np.min(z) < 1e-14:
        raise ValueError("Can't put in non-positive z values.")

    J_plus = 0
    J_minus = 0

    J_prime_plus = 0
    J_prime_minus = 0

    old_term_plus = 0
    new_term_plus = 1 / gamma(nu + 1) * (z/2) ** nu

    old_term_minus = 0
    new_term_minus = 1 / gamma(-nu + 1) * (z/2) ** (-nu)

    J_plus += new_term_plus
    J_minus += new_term_minus

    old_der_plus = 0
    old_der_minus = 0

    new_der_plus = new_term_plus * nu / z
    new_der_minus = new_term_minus * -nu / z

    J_prime_plus += new_der_plus
    J_prime_minus += new_der_minus

    d_p = np.abs(new_term_plus - old_term_plus)
    d_m = np.abs(new_term_minus - old_term_minus)
    D_p = np.abs(new_der_plus - old_der_plus)
    D_m = np.abs(new_der_minus - old_der_minus)
    d = max(np.max(d_m), np.max(d_p), np.max(D_m), np.max(D_p))

    old_term_plus = new_term_plus
    old_term_minus = new_term_minus
    old_der_plus = new_der_plus
    old_der_minus = new_der_minus

    m = 1
    while np.sum(d) > tol:

        if m > maxiter:
            print("Maximum iterations exceeded without convergence.")
            break

        new_term_plus = old_term_plus * (1 / (m * (nu + m)) * (z / 2))
        new_term_minus = old_term_minus * (1 / (m * (-nu + m)) * (z / 2))

        new_der_plus = new_term_plus * (nu / 2 + m)
        new_der_minus = new_term_minus * (-nu / 2 + m)

        new_term_plus = new_term_plus * (z / 2)
        new_term_minus = new_term_minus * (z / 2)

        d_p = np.abs(new_term_plus - old_term_plus)
        d_m = np.abs(new_term_minus - old_term_minus)
        D_p = np.abs(new_der_plus - old_der_plus)
        D_m = np.abs(new_der_minus - old_der_minus)
        d = max(np.max(d_m), np.max(d_p), np.max(D_m), np.max(D_p))

        J_plus += new_term_plus
        J_minus += new_term_minus

        J_prime_plus += new_der_plus
        J_prime_minus += new_der_minus

        old_term_plus = new_term_plus
        old_term_minus = new_term_minus

        old_der_plus = new_der_plus
        old_der_minus = new_der_minus

        m += 1

    I_nu = J_plus
    Ip = J_prime_plus

    K = np.pi / 2 * (J_minus - J_plus) / np.sin(nu * np.pi)
    Kp = np.pi / 2 * (J_prime_minus - J_prime_plus) / np.sin(nu * np.pi)

    C = {'I': I_nu, 'Ip': Ip, 'K': K, 'Kp': Kp}

    return C


# def Bessel_Modified_large_inputs(nu, z, tol=1e-20, maxiter=10000):
#     """Compute Bessel function of first kind with complex order nu and\
#     complex input z.

#     Based on Asymptotic expansion in section 10.17(i) of the DLMF (Digital\
#     Library of Mathematical Functions).  To be used for large, positive real\
#     z. Not likely to hold for large order.

#     Returns
#     -------
#     J, Jp, Y, Yp, H1, H1p, H2, H2p: in that order.
#     """
#     C = 4 * nu ** 2

#     sum_I = 0
#     sum_K = 0
#     sum_Ip = 0
#     sum_Kp = 0

#     end = C + 3

#     old_term = 1
#     k = 1

#     new_term = old_term * (-1 * (C - (2 * k - 1) ** 2)) / (z * k * 8)
#     der_term = old_term * -1 * end / (z * k * 8)

#     d = np.abs(new_term)
#     dd = np.abs(der_term)

#     sum_I += new_term
#     sum_der += der_term

#     old_term = new_term
#     k += 1

#     while np.sum(d) > tol or np.sum(dd) > tol:

#         if k > maxiter:
#             print("Maximum iterations exceeded without convergence.")
#             break

#         new_term = old_term * (-1 * (C - (2 * k - 1) ** 2)) / (z * k * 8)
#         end = end + 4 * (2 * k - 1)
#         new_der_term = old_term * -1 * end / (z * k * 8)

#         d = np.abs(new_term - old_term)
#         dd = np.abs(new_der_term - der_term)

#         if k % 2 == 0:
#             sum_even_func += new_term
#             sum_even_der += new_der_term
#         else:
#             sum_odd_func += new_term
#             sum_odd_der += new_der_term

#         old_term = new_term
#         der_term = new_der_term

#         k += 1

#     w = z - .5 * nu * np.pi - .25 * np.pi
#     A = np.sqrt(2 / (np.pi * z))

#     cos_w, sin_w = np.cos(w), np.sin(w)

#     J = A * (cos_w * sum_even_func + sin_w * sum_odd_func)
#     Y = A * (sin_w * sum_even_func - cos_w * sum_odd_func)

#     Jp = - A * (sin_w * sum_even_der - cos_w * sum_odd_der)
#     Yp = A * (cos_w * sum_even_der + sin_w * sum_odd_der)

#     H1 = J + 1j * Y
#     H2 = J - 1j * Y

#     H1p = Jp + 1j * Yp
#     H2p = Jp - 1j * Yp

#     C = {'J': J, 'Y': Y, 'Jp': Jp, 'Yp': Yp,
#          'H1': H1, 'H1p': H1p, 'H2': H2, 'H2p': H2p}

#     return C
