#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 12 23:06:34 2021

@author: pv
"""
import ngsolve as ng
from fiberamp.fiber.microstruct.pbg import PBG
from fiberamp.fiber.microstruct.pbg.fiber_dicts.step import params

from pyeigfeast.spectralproj.ngs import NGvecs, SpectralProjNGGeneral

params['t_buffer'] = 0
params['r_fiber'] = 5.5
params['t_outer'] = 4.5
params['pml_maxh'] = 4.5
params['clad_maxh'] = 4
params['tube_maxh'] = 4

A = PBG(params)
A.refine()

p = 3

# Using type1=True is bad for some reason
TVE = ng.HCurl(A.mesh, order=p, type1=False, complex=True)
# which it would be good to know why.
TVH = ng.VectorH1(A.mesh, order=p, type1=False, complex=True)
Z = ng.H1(A.mesh, order=p, dirichlet='OuterCircle', complex=True)

EH = ng.FESpace([TVE, Z, TVH, Z])


def curl(F):
    dFxdx, dFxdy, dFydx, dFydy = ng.grad(F)
    return dFydx - dFxdy


def VH1_ip0(F, G):
    F1, F2, F3, F4 = ng.grad(F)
    G1, G2, G3, G4 = ng.grad(G)
    return F1 * G1 + F2 * G2 + F3 * G3 + F4 * G4


E, e, H, h = EH.TrialFunction()

D, d, G, g = EH.TestFunction()

Hx, Hy = H[:]
Gx, Gy = G[:]

Ex, Ey = E[:]
Dx, Dy = D[:]

mu = 1
w = A.k
eps = A.N ** 2     # we assume mu0 = eps0 = 1

A0 = ng.BilinearForm(EH, check_unused=False)
A0 += (e * curl(G) + 1j * mu * w * H * G) * ng.dx
A0 += (g * curl(E) + 1j * mu * w * h * g) * ng.dx
A0 += (h * curl(D) - 1j * eps * w * E * D) * ng.dx
A0 += (d * curl(H) - 1j * eps * w * e * d) * ng.dx

A1 = ng.BilinearForm(EH, check_unused=False)
A1 += -1j * (Ey * Gx - Ex * Gy) * ng.dx
A1 += -1j * (Hy * Dx - Hx * Dy) * ng.dx


AA = [A0, A1]

with ng.TaskManager():
    for i in range(len(AA)):
        try:
            AA[i].Assemble()
        except Exception:
            print('*** Trying again with larger heap')
            ng.SetHeapSize(int(1e9))
            AA[i].Assemble()

MM = ng.BilinearForm(EH, check_unused=False)
MM += (E * D + e * d + H * G + h * g) * ng.dx
MM += (ng.grad(e) * ng.grad(d) + ng.grad(h) * ng.grad(g)) * ng.dx
# MM += ng.curl(E) * ng.curl(D) * ng.dx
# MM += VH1_ip0(H, G) * ng.dx

MM.Assemble()


nspan = 4

Y = NGvecs(EH, nspan, M=MM.mat)
Yl = Y.create()
Y.setrandom(seed=1)
Yl.setrandom(seed=1)

ctr = 18.50295547
rad = .1
npts = 2

P = SpectralProjNGGeneral(EH, A0.mat, A1.mat, M=MM.mat, radius=rad, center=ctr,
                          npts=npts, rhoinv=.9,
                          quadrule='ellipse_trapez_shift')


Z, Y, hist, Yl = P.feast(Y, Yl=Yl, hermitian=False,
                         nrestarts=0, niterations=20, stop_tol=1e-14)
