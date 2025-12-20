#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 14 21:24:33 2021

@author: pv
"""

import numpy as np
a = np.array([-1+1j, 0-1j, 1])


def ir(arr):
    return arr.imag + 1j * arr.real


def jc(arr):
    return 1j * arr.conjugate()


print(a)
imag_sorted = ir(np.sort(ir(a)))
print(imag_sorted)

print('\n', a)
imag_sorted = jc(np.sort(jc(a)))
print(imag_sorted)

print('\n', a)
imag_sorted = 1j * (np.sort(1j * a.conjugate())).conjugate()
print(imag_sorted)
