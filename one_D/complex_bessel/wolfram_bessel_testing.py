#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 23 19:52:37 2021.

@author: pv
"""
import numpy as np
import fiberamp.fiber.bent1D.complex_bessel as cb

from scipy.optimize import minimize

# %%
model = {'Inner': cb.BesselJ,
         'Core1': cb.Hankel1,
         'Core2': cb.Hankel2,
         'Outer': cb.Hankel2,
         }

n1 = 1.48
n2 = 1.45
wavelength = np.pi/2     # huge wavelength
k0 = 2 * np.pi / wavelength     # k0 approximately 1
d = 1.1                 # big radius 1.1 meters


R = 400 * d
a = R - d
b = R + d

a1 = n1 * k0 * a
b1 = n1 * k0 * b
a2 = n2 * k0 * a
b2 = n2 * k0 * b
a1, b1, a2, b2    # check if we are in large r range

# %%


def f(nu, a, b, n1, n2, wavelength, model):
    det = cb.Bessel_determinant_custom(
        nu, a, b, n1, n2, wavelength, model, True)
    return np.log(np.abs(det))


args = (a, b, n1, n2, wavelength, model)

f(1, *args)

# %%

nu_guess = 2583.1256 - .0703j  # Pretty good guess, I'll save it

x0 = nu_guess
rmin, rmax = 2583.1, 2583.14
imin, imax = -.071j, -.069j

bnds = ((rmin, rmax), (imin, imax))
res = minimize(f, x0, method='Nelder-Mead', args=args, tol=1e-6)
