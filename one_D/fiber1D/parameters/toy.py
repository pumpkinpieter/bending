#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jun 13 20:56:39 2021.

@author: pv
"""
import numpy as np

# Dimensional radii
r_core = 1
r_clad = 2
r_polymer = 17e-6
r_buffer = 17e-6
r_left = -19e-6
r_right = 19e-6

# Scaling factor
L = 1

# Non-Dimensionalized radii
R_left = r_left/L
R_right = r_right/L
R_core = r_core/L
R_clad = r_clad/L


bdry_points = [-R_clad, -R_core, R_core, R_clad] 
points_per_region = [8000, 1000, 8000]
regions = ['clad', 'core', 'clad']

mesh_dict = {'bdry_points': bdry_points,
             'points_per_region': points_per_region,
             'regions': regions
             }

n_core = np.sqrt(5)
n_clad = 1
n_poly = 1
n_buffer = 1
n_outer = 1
n0 = n_clad
wavelength = 2 * np.pi 

refractive_index_dict = {'core': n_core,
                         'clad': n_clad,
                         'poly': n_poly,
                         'buffer': n_buffer,
                         'outer': n_outer
                         }

params = {
    'r_core': r_core,
    'r_clad': r_clad,
    'r_polymer': r_polymer,
    'r_buffer': r_buffer,
    'r_left': r_left,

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
    'n_buffer': n_buffer,
    'n_poly': n_poly,
    'wavelength': wavelength,
    'refractive_index_dict': refractive_index_dict
}
