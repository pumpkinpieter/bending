#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 17 18:02:48 2021

@author: pv
"""

import netgen.geom2d as geom2d
import ngsolve as ng
import numpy as np
from scipy.special import jv, jvp, h1vp, hankel1, h2vp, hankel2
from scipy.special import kv, kvp
from bending.two_D.step_exact.step_exact_utility_functions import r, theta, \
    Jv, Hankel1, Hankel2, Kv
from ngsolve import exp


class StepApprox():
    """Approximate modes based on smooth interface conditions."""

    def __init__(self, params):

        for key, value in params.items():
            if key in ['wavelength', 'n_core', 'n_clad']:
                pass
            setattr(self, key, value)

        # Create geometry
        self.geo = self.geometry(self.r_core, self.r_clad, self.scale)

        # Create Mesh
        self.mesh = self.create_mesh()
        self.refinements = 0
        self.wavelength = params['wavelength']
        self.n_core = params['n_core']
        self.n_clad = params['n_clad']

    @property
    def wavelength(self):
        """Get wavelength."""
        return self._wavelength

    @wavelength.setter
    def wavelength(self, wl):
        """ Set wavelength and associated material parameters."""
        self._wavelength = wl
        self.k0 = 2 * np.pi / self._wavelength

        try:
            self.k_core = self.k0 * self.n_core
        except AttributeError:
            pass
        try:
            self.k_clad = self.k0 * self.n_clad
        except AttributeError:
            pass

    @property
    def n_core(self):
        """Get N."""
        return self._n_core

    @n_core.setter
    def n_core(self, n):
        self._n_core = n
        try:
            self.k_core = self.k0 * self._n_core
        except AttributeError:
            pass

    @property
    def n_clad(self):
        """Get N."""
        return self._n_clad

    @n_clad.setter
    def n_clad(self, n):
        self._n_clad = n
        try:
            self.k_clad = self.k0 * self._n_clad
        except AttributeError:
            pass

    def create_mesh(self):
        """Set materials, max diameters and create mesh."""
        # Set the materials for the domain.

        self.geo.SetMaterial(1, 'core')
        self.geo.SetMaterial(2, 'clad')

        # Set the maximum mesh sizes in subdomains

        self.geo.SetDomainMaxH(1, self.core_maxh)
        self.geo.SetDomainMaxH(2, self.clad_maxh)

        mesh = ng.Mesh(self.geo.GenerateMesh())
        mesh.Curve(10)

        return mesh

    def reset_mesh(self):
        """Reset to original mesh."""
        self.geo = self.geometry(self.r_core, self.r_clad, self.scale)
        self.mesh = self.create_mesh()

    def geometry(self, r_core, r_clad, scale):
        """Make Geometry."""
        geo = geom2d.SplineGeometry()

        R_core = r_core / scale
        R_clad = r_clad / scale

        geo.AddCircle(c=(0, 0), r=R_core, leftdomain=1, rightdomain=2,
                      bc='core_cladding_interface')

        geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=2,
                      bc='OuterCircle')

        return geo

    def refine(self):
        """Refine mesh by dividing each triangle into four."""
        self.refinements += 1
        self.mesh.ngmesh.Refine()
        self.mesh = ng.Mesh(self.mesh.ngmesh.Copy())
        self.mesh.Curve(10)

    def beta_from_Z(self, Z):
        """ Returns non-dimensional physical propagation constants (β), given
        non-dimensional Z values: β = sqrt(L²k²n₀² - Z²) . (L is scale) """

        Z = np.array(Z, dtype=np.complex128)

        v2 = (self.scale*self.k_clad)**2 - Z**2

        return np.sqrt(v2)

    def Z_from_beta(self, beta):
        """ Return non-dimensional Z, given non-dimensional beta, ie,
        return Z = L (k²n₀² - β²)^1/2. """

        beta = np.array(beta, dtype=np.complex128)

        Z2 = (self.scale * self.k_clad) ** 2 - beta ** 2

        return np.sqrt(Z2)

    def power(self, E, H, real_power=True, bent=False):
        """
        Find power of mode with electric and magnetic fiels E and H.
        If E and H are from different modes, this method finds dot product
        of the two modes according to the orthogonality type relationship
        found in Marcuse, Light Transmission Optics 2nd edition, eq 8.5.12 (and
        also in Snyder's Optical Waveguide Theory equation 11-13).

        Parameters
        ----------
        E : ngsolve coefficient function
            Electric of first mode organized as E = [Ex, Ey, Ez] (or
            [Er, Ephi, Ez] for bend modes)
        H : same type as E
            Magnetic field of second mode (organized in same way).
        bent : bool, optional
            Determines if mode is experiencing bending and changes vector
            corresponding to direction of propagation to correspond. The
            default is False.

        Returns
        -------
        p : float or complex
            Returns power if E and H belong to same mode.  Returns 'dot
            product type' value if E and H belong to distinct modes.

        """

        if bent:
            e = ng.CoefficientFunction((0, 1, 0))
        else:
            e = ng.CoefficientFunction((0, 0, 1))
        Sm = ng.Cross(E, ng.Conj(H))
        p = 1/2 * ng.Integrate(Sm * e, self.mesh)
        return p

# Determinant Function

    def smooth_det_beta(self, beta, nu, clad='h1'):
        """
        Return determinant of matching matrix for approximate mode (based on
        the weakly guiding assumption).  This determinant arises from matching
        the values and derivatives of bessel functions at the interface.
        Assumes scaled betas are provided.
        """
        if type(nu) is not int:
            raise ValueError('Only integer nu values allowed.')

        beta = np.array(beta, dtype=np.complex128)

        a = self.r_core / self.scale
        k_core = self.k_core * self.scale
        k_clad = self.k_clad * self.scale

        K = np.sqrt(k_core**2 - beta ** 2)
        G = np.sqrt(beta**2 - k_clad ** 2)

        if clad == 'h2':
            A = K * jvp(nu, K * a) * hankel2(nu, 1j * G * a)
            B = 1j * G * h2vp(nu, 1j * G * a) * jv(nu, K * a)

        elif clad == 'h1':
            A = K * jvp(nu, K * a) * hankel1(nu, 1j * G * a)
            B = 1j * G * h1vp(nu, 1j * G * a) * jv(nu, K * a)

        elif clad == 'kv':
            A = K * jvp(nu, K * a) * kv(nu, G * a)
            B = G * kvp(nu, G * a) * jv(nu, K * a)

        return A - B

    def smooth_det_z(self, Z, nu, clad='h1'):
        """Smooth deteriminant in Z plane."""
        if type(nu) is not int:
            raise ValueError('Only integer nu values allowed.')

        Z = np.array(Z, dtype=np.complex128)

        R0 = self.r_core / self.scale
        k_core = self.k_core * self.scale
        k_clad = self.k_clad * self.scale

        V2 = R0**2 * (k_core**2 - k_clad**2)
        X = np.sqrt(V2 + Z**2)

        if clad == 'h1':
            A = Z * jv(nu, X) * h1vp(nu, Z)
            B = X * jvp(nu, X) * hankel1(nu, Z)

        elif clad == 'h2':
            A = Z * jv(nu, X) * h2vp(nu, Z)
            B = X * jvp(nu, X) * hankel2(nu, Z)

        elif clad == 'kv':
            A = Z * jv(nu, X) * kvp(nu, Z)
            B = X * jvp(nu, X) * kv(nu, Z)

        else:
            raise ValueError('Only h1, h2, or kv allowed in cladding.')

        return A - B

    def smooth_modes_beta(self, beta, nu, A=1, clad='h1'):
        """Approximate modes based on smooth matching conditions.  Beta
        assumed to be pre scaled by scaling factor."""

        a = self.r_core / self.scale
        k_core = self.k_core * self.scale
        k_clad = self.k_clad * self.scale

        G = np.sqrt(beta ** 2 - k_clad ** 2)
        K = np.sqrt(k_core ** 2 - beta ** 2)

        JvKr = Jv(K * r, nu)
        einu = exp(1j * nu * theta)
        Mode_core = A * JvKr * einu

        if clad == 'h2':
            B = jv(nu, K * a) / hankel2(nu, 1j * G * a) * A
            H2Gr = Hankel2(1j * G * r, nu)
            Mode_clad = B * H2Gr * einu

        elif clad == 'h1':
            B = jv(nu, K * a) / hankel1(nu, 1j * G * a) * A
            H1Gr = Hankel1(1j * G * r, nu)
            Mode_clad = B * H1Gr * einu

        elif clad == 'kv':
            B = jv(nu, K * a) / kv(nu, G * a) * A
            KGr = Kv(G * r, nu)
            Mode_clad = B * KGr * einu

        return ng.CoefficientFunction([Mode_core, Mode_clad])

    def smooth_modes_z(self, Z, nu, A=1, clad='h1'):
        """Mode profiles determined from Z plane propagation constants."""

        R0 = self.r_core / self.scale
        k_core = self.k_core * self.scale
        k_clad = self.k_clad * self.scale

        V2 = R0**2 * (k_core**2 - k_clad**2)
        X = np.sqrt(V2 + Z**2)

        JvXr = Jv(X * r, nu)
        einu = exp(1j * nu * theta)
        Mode_core = A * JvXr * einu

        if clad == 'h1':
            B = jv(nu, X) / hankel1(nu, Z) * A
            H1Zr = Hankel1(Z * r, nu)
            Mode_clad = B * H1Zr * einu

        elif clad == 'h2':
            B = jv(nu, X) / hankel2(nu, Z) * A
            H2Zr = Hankel2(Z * r, nu)
            Mode_clad = B * H2Zr * einu

        elif clad == 'kv':
            B = jv(nu, X) / kv(nu, Z) * A
            KvZr = Kv(Z * r, nu)
            Mode_clad = B * KvZr * einu

        else:
            raise ValueError('Only clad=h1, h2 or kv allowed.')

        return ng.CoefficientFunction([Mode_core, Mode_clad])
