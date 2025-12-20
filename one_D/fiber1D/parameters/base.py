#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jun 13 20:56:39 2021.

@author: pv
"""
from numpy import pi

# Dimensional radii
r_core = 2.6e-6
r_clad = 3.5e-6
r_left = -8e-6
r_right = 8e-6

# Scaling factor
L = 1e-6

# Non-Dimensionalized radii
R_core = r_core/L
R_clad = r_clad/L
R_left = r_left/L
R_right = r_right/L

bdry_points = [R_left, -R_clad, -R_core, R_core, R_clad, R_right]
points_per_region = [1000, 2000, 3000, 2000, 2000]
regions = ['l_pml', 'clad', 'core', 'clad', 'r_pml']

mesh_dict = {'bdry_points': bdry_points,
             'points_per_region': points_per_region,
             'regions': regions
             }

n_core = 1.48
n_clad = 1.45
n0 = 1.45
wavelength = pi / 2 * 1e-6

refractive_index_dict = {'core': n_core,
                         'clad': n_clad,
                         'l_pml': n0,
                         'r_pml': n0
                         }

params = {
    'r_core': r_core,
    'r_clad': r_clad,
    'r_left': r_left,
    'r_right': r_right,

    'L': L,
    'R_left': R_left,
    'R_right': R_right,
    'R_core': R_core,
    'R_clad': R_clad,

    'bdry_points': bdry_points,
    'points_per_region': points_per_region,
    'regions': regions,
    'mesh_dict': mesh_dict,

    'n0': n0,
    'n_core': n_core,
    'n_clad': n_clad,
    'wavelength': wavelength,
    'refractive_index_dict': refractive_index_dict
}
