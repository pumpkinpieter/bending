#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 14 18:57:06 2021

@author: pv
"""
import matplotlib.pyplot as plt
import numpy as np
from fiberamp.fiber.bending.one_D.fiber1D import fiber1D
from fiberamp.fiber.bending.one_D.parameters.base import params

A = fiber1D(params)
A.wavelength = 2.975e-6

# %%
r = .01
c = 2.24
contourquad = A.elliptical_contour_imag(c*1j, r, 16, .8)

# %% Plot ellipse

z = contourquad['z']
plt.plot(z.real, z.imag)
plt.axis('equal')

# %%  Check that inside function works

inside = contourquad['within']
xs = 2*r * np.random.random(1000) - r
ys = 2*r * np.random.rand(1000) - r + c
zs = xs + 1j * ys

inlist = inside(zs)

z = contourquad['z']
plt.plot(z.real, z.imag)

plt.plot(xs[inlist], ys[inlist], 'bo')
plt.plot(xs[np.where(inlist == True, False, True)],
         ys[np.where(inlist == True, False, True)], 'ro')
plt.axis('equal')


# %% Find mode

z, y, fes = A.modes(p=1, nspan=3, contourquad=contourquad)

# %%

for i in range(len(y)):
    A.plotsol(z, y, fes, i)
