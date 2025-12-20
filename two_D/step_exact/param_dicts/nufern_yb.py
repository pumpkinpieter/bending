#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 17 18:52:37 2021

@author: pv
"""
import numpy as np

# Geometric Parameters (Dimensional).

r_core = 1.25e-5     # radius of core region
r_clad = 2.5 * r_core        # radius of cladding region
scale = r_core      # scaling factor

# Refractive indices

n_core = 1.450971   # refractive index of core
NA = 0.06
n_clad = np.sqrt(n_core*n_core - NA*NA)  # refractive index of cladding

wavelength = 1.064e-6  # wavelength in vacuum

# Mesh Parameters. Non-Dimensional

clad_maxh = .05 * r_clad / r_core
core_maxh = .08 * r_core / r_core

params = {

    'r_core': r_core,
    'r_clad': r_clad,
    'scale': scale,

    'n_core': n_core,
    'n_clad': n_clad,
    'wavelength': wavelength,

    'clad_maxh': clad_maxh,
    'core_maxh': core_maxh,
}
