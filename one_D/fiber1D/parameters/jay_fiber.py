#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 15 17:13:45 2021.

@author: pv
"""
import numpy as np

# Dimensional radii
r_core = 1
r_clad = 3
r_polymer = 4
r_buffer = 4
r_left = -4
r_right = 4

# Scaling factor
L = 1

# Non-Dimensionalized radii
R_left = r_left/L
R_right = r_right/L
R_core = r_core/L
R_clad = r_clad/L

bdry_points = [R_left, -R_clad, -R_core, R_core, R_clad, R_right]
points_per_region = [2500, 5000, 5000, 5000, 2500]
regions = ['outer', 'clad', 'core', 'clad', 'outer']

mesh_dict = {'bdry_points': bdry_points,
             'points_per_region': points_per_region,
             'regions': regions
             }

n_core = np.sqrt(17)
n_clad = np.sqrt(13)
n_poly = 1
n_buffer = 1
n_outer = 1
n0 = 1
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
    'n_buffer': n_buffer,
    'n_poly': n_poly,
    'wavelength': wavelength,
    'refractive_index_dict': refractive_index_dict
}
