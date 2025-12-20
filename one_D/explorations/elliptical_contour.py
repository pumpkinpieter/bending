#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 14 22:05:20 2021

@author: pv
"""

# =============================================================================
# Overall, using an elliptical contour aligned along imaginary axis doesn't
# change much here.  Using the full circular contour converges just as fast and
# picks up same modes.  Perhaps if there were more eigvals with non-zero real
# part in this part of the complex plane this contour would help remove them,
# assuming we didn't want them that is.  Remains to be seen if it could be
# useful in that case.
# =============================================================================


import numpy as np
from fiberamp.fiber.bending.one_D.fiber1D import fiber1D
from fiberamp.fiber.bending.one_D.parameters.base import params

A = fiber1D(params)

# %%

z, y, fes, history, P = A.modes(center=4.4j, rad=.2, p=1, nspan=30,
                                npts=4, niterations=20, sort_imag=True)

# %%

for i in range(len(y)):
    A.plotsol(z, y, fes, i, title=str(z[i]))

# %%  Try an elliptical contour

contourquad = A.elliptical_contour_imag(4.4j, .2, 4, .9)

# %%

z, y, fes, history, P = A.modes(p=1, nspan=30, contourquad=contourquad,
                                niterations=20, sort_imag=True)

# %%

for i in range(len(y)):
    A.plotsol(z, y, fes, i)
