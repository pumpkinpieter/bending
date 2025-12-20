#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 21 19:56:04 2021

@author: pv
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.special as sp
from complex_bessel import Bessel_small_inputs

# %%

xs = np.linspace(2, 12, 1000)
js = sp.jv(3, xs)
ys = sp.yv(3, xs)
jps = sp.jvp(3, xs)
yps = sp.yvp(3, xs)

# %%

plt.plot(xs, yps)

# %%

D = Bessel_small_inputs(3, xs)

# %%
plt.plot(xs, D['Yp'].real)

# %%

Yps = D['Yp'].real
