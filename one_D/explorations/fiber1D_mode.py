#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jun 13 22:38:20 2021.

@author: pv
"""
import numpy as np
from fiberamp.fiber.bending.one_D.fiber1D import fiber1D
from fiberamp.fiber.bending.one_D.parameters.base import params

A = fiber1D(params)

# %%

z, y, fes, history, P = A.modes(center=3j, rad=2, p=1, nspan=50,
                                npts=8, niterations=20, sort_imag=True)

# =============================================================================
# Note important thing: we aren't sorting eigvals, so we might be computing
# the wrong distance between eigenvalues during sucessive iterations.
# Sorting and comparing the imaginary parts makes convergence much faster
# and seems to yield same results.
# =============================================================================

# %%

for i in range(len(y)):
    A.plotsol(z, y, fes, i, title=str(z[i]))

# %%

z, y, fes, history, P = A.modes(center=4.4361j, rad=.01, p=4, nspan=3,
                                npts=8, niterations=20, sort_imag=True)

# %%

for i in range(len(y)):
    A.plotsol(z, y, fes, i, title=str(z[i]))

# %%
A
