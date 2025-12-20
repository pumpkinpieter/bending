#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 17 19:48:53 2022

@author: pv
"""
import ngsolve as ng
import numpy as np
from ngsolve import x as xh
from ngsolve import y as yh
from bending.two_D.mode_class.Scalar_Mode import Scalar_Mode
from bending.two_D.mode_class.Vector_Mode import Vector_Mode


class Mode(Scalar_Mode, Vector_Mode):
    """Parent class for scalar and vector modefinding methods.

    Contains methods for creation of PML, as well as general modefinding
    utility functions."""

    def __init__(self):

        child_attributes = ['mesh', 'scale', 'n0', 'R', 'Rout', 'N', 'k0']

        for att in child_attributes:
            if not hasattr(self, att):
                raise ValueError('Input must have attribute ' + att)

        print('ModeSolver: Checking if mesh has required regions')

        if sum(self.mesh.Materials('Outer').Mask()) == 0:
            raise ValueError('Input mesh must have a region called Outer')
        if sum(self.mesh.Boundaries('OuterCircle').Mask()) == 0:
            raise ValueError('Input mesh must have a boundary ' +
                             'called OuterCircle')

        # Set Vacuum physical constants
        self.eps0 = 8.85418782e-12
        self.mu0 = 1.25663706e-6
        self.eta0 = np.sqrt(self.mu0 / self.eps0)

        # Set default Projector and spans
        self.P = None
        self.Y = None
        self.Yl = None
        self.betas = None

        super(Mode, self).__init__()

# Function giving power of Mode (and determining Orthogonality between modes)

    def power(self, E, H, real_power=True, bent=False):
        """
        Find power of mode with electric and magnetic fiels E and H.
        If E and H are from different modes, this method finds dot product
        of the two modes according to the orthogonality type relationship
        found in Marcuse, Light Transmission Optics 2nd edition, eq 8.5.12 (and
        also in Snyder's Optical Waveguide Theory equation 11-13). Note that
        it's not clear that this function is approprtiate for bent modes; bent
        option is only given so we can try it out.  More research needed there.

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

# Common NGSolve associated functions ####

    def rot(self, f, boundary=False):
        'Rot function for interior (non-PML) regions'
        if boundary:
            fx, fy = ng.grad(f).Trace()
            return ng.CoefficientFunction((fy, -fx))
        else:
            fx, fy = ng.grad(f)
            return ng.CoefficientFunction((fy, -fx))

    def curl(self, F, space='hcurl', boundary=False):
        'Curl function for interior (non-PML) regions'
        dFxdx, dFxdy, dFydx, dFydy = self.field_gradient(F, space,
                                                         boundary)
        return dFydx - dFxdy

# PML functions ###

    def field_gradient(self, F, space='hcurl', boundary=False):
        """ Returns correct gradient of fields.

        In NGSolve different spaces return their gradients in
        different order. We assume the standard return ordering of
        dFxdx, dFxdy, dFydx, dFydy, and enforce that using this
        function."""

        if not boundary:
            A, B, C, D = ng.grad(F)
            if space == 'hcurl':
                return A, C, B, D
            elif space == 'vech1':
                return A, B, C, D
            else:
                raise NotImplementedError('Space must be hcurl or vech1')
        else:
            A, B, C, D = ng.grad(F).Trace()
            if space == 'hcurl':
                return A, C, B, D
            elif space == 'vech1':
                return A, B, C, D
            else:
                raise NotImplementedError('Space must be hcurl or vech1')

    def pml_functions(self, pml_type, alpha, alpha_vert=None, R_bend=None):
        """Create necessary functions for pml."""

        if pml_type == 'radial':

            # Original radial variable ρh
            ρh = ng.sqrt(xh**2 + yh**2)

            # Radial PML function ρ(ρh)
            ρ = (1 + alpha) * (ρh - self.R) + self.R

            # Derivative of Radial PML function w/r/t radial variable ρ
            dρdρh = 1 + alpha

            # Mapped x, y variables (imaginary)
            x = ρ * xh / ρh
            y = ρ * yh / ρh

            if R_bend is not None:
                x = x + R_bend

            # derivatives and determinant

            dxdxh = dρdρh * (xh / ρh) ** 2 + ρ * (yh ** 2 / ρh ** 3)
            dxdyh = dρdρh * (yh * xh / ρh ** 2) - ρ * (yh * xh / ρh ** 3)

            dydyh = dρdρh * (yh / ρh) ** 2 + ρ * (xh ** 2 / ρh ** 3)
            dydxh = dρdρh

            det_radial = dxdxh * dydyh - dydxh * dxdyh

            Jac_radial_inv_trans = 1/det_radial * \
                ng.CoefficientFunction(
                    (dydyh, -dydxh, -dxdyh, dxdxh), dims=(2, 2))

            Jac_radial = ng.CoefficientFunction(
                (dxdxh, dxdyh, dydxh, dydyh), dims=(2, 2))

            def curl_radial_pml(F, space='hcurl', boundary=False):
                dFxdx, dFydx, dFxdy, dFydy = self.field_gradient(F, space,
                                                                 boundary)
                grad_Fx, grad_Fy = ng.CoefficientFunction(
                    (dFxdx, dFxdy)), ng.CoefficientFunction((dFydx, dFydy))

                grad_Fx_h = Jac_radial_inv_trans * grad_Fx
                grad_Fy_h = Jac_radial_inv_trans * grad_Fy

                return grad_Fy_h[0] - grad_Fx_h[1]

            def grad_radial_pml(f, boundary=False):
                if not boundary:
                    return Jac_radial_inv_trans * ng.grad(f)
                else:
                    return Jac_radial_inv_trans * ng.grad(f).Trace()

            def rot_radial_pml(f, boundary=False):
                return Jac_radial_inv_trans * self.rot(f, boundary=boundary)

            return {'curl_pml': curl_radial_pml,
                    'grad_pml': grad_radial_pml,
                    'rot_pml': rot_radial_pml,
                    'J': Jac_radial,
                    'J_inv_T': Jac_radial_inv_trans,
                    'det': det_radial,
                    'x_pml': x,
                    'y_pml': y
                    }

        elif pml_type == 'square':

            if alpha_vert is None:
                alpha_vert = alpha
            if R_bend is not None:
                rh = xh + R_bend
            else:
                rh = xh

            # left/right start points for PML
            Lft, Rgt = -self.R, self.R
            # upper/lower start points for PML
            Lwr, Upr = -self.R, self.R

            # W = self.Rout - self.R  # width of PML

            # Create alpha modulator functions

            # function for Right PML
            Rgt_func = ng.IfPos(xh - Rgt, xh - Rgt, 0)
            # function for Left PML (turned on)
            Lft_func = ng.IfPos(Lft - xh, -1 * (Lft - xh), 0)

            # function for Upper PML
            Upr_func = ng.IfPos(yh - Upr, yh - Upr, 0)
            # function for Lower PML
            Lwr_func = ng.IfPos(Lwr - yh, yh - Lwr, 0)

            # total horizontal alpha function
            rh_alpha_func = ng.IfPos(xh, Rgt_func, Lft_func)

            # total vertical alpha function
            yh_alpha_func = ng.IfPos(yh, Upr_func, Lwr_func)

            # Create derivatives of alpha modulator functions
            Rgt_func_prime = ng.IfPos(xh - Rgt, 1, 0)
            Lft_func_prime = ng.IfPos(Lft - xh, 1, 0)

            Upr_func_prime = ng.IfPos(yh - Upr, 1, 0)
            Lwr_func_prime = ng.IfPos(Lwr - yh, 1, 0)

            rh_alpha_func_prime = ng.IfPos(xh, Rgt_func_prime, Lft_func_prime)
            yh_alpha_func_prime = ng.IfPos(yh, Upr_func_prime, Lwr_func_prime)

            r_square = rh + alpha * rh_alpha_func
            y_square = yh + alpha_vert * yh_alpha_func

            r_square_prime = 1 + alpha * rh_alpha_func_prime
            y_square_prime = 1 + alpha_vert * yh_alpha_func_prime

            det_square = r_square_prime * y_square_prime

            Jac_square = ng.CoefficientFunction(
                (r_square_prime, 0, 0, y_square_prime), dims=(2, 2))
            Jac_square_inv_trans = ng.CoefficientFunction(
                (1/r_square_prime, 0, 0, 1/y_square_prime), dims=(2, 2))

            def curl_square_pml(F, space='hcurl', boundary=False):
                dF1d1, dF1d2, dF2d1, dF2d2 = self.field_gradient(F, space,
                                                                 boundary)
                return 1 / r_square_prime * dF2d1 - 1 / y_square_prime * dF1d2

            def grad_square_pml(f, boundary=False):
                if boundary:
                    return Jac_square_inv_trans * (ng.grad(f).Trace())
                else:
                    return Jac_square_inv_trans * ng.grad(f)

            def rot_square_pml(f, boundary=False):
                return Jac_square_inv_trans * self.rot(f, boundary=boundary)

            return {'curl_pml': curl_square_pml,
                    'grad_pml': grad_square_pml,
                    'rot_pml': rot_square_pml,
                    'J': Jac_square,
                    'J_inv_T': Jac_square_inv_trans,
                    'det': det_square,
                    'x_pml': r_square,
                    'y_pml': y_square
                    }
        else:
            raise NotImplementedError(("Pml type must be radial or square."))

# Utility functions ###

    def CL(self, beta):
        """Confinement loss of mode.

        Note that this takes the absolute value, so it is independent of
        the chosen sign convention."""
        return np.abs(20 * beta.imag / np.log(10))

    def betafrom(self, Z2):
        """
        Returns physical propagation constants (β), given
        nondimensional Z² values, input in Z2, per the formula
        β = sqrt(L²k²n₀² - Z²) / L . """
        return np.sqrt((self.scale*self.k0*self.n0)**2 - Z2) / self.scale

    def sqrZfrom(self, betas, n0=None):
        """ Return values of nondimensional Z squared, given physical
        propagation constants betas, ie, return Z² = L² (k²n₀² - β²), allowing
        for altered base n0 value. """
        if n0 is None:
            n_0 = self.n0
        else:
            n_0 = n0
        return (self.scale * self.k0 * n_0) ** 2 - (self.scale * betas) ** 2

    def boundarynorm(self, y):
        """
        Returns  L² norm of all functions in the span y restricted to
        the outermost boundary r= Rout.
        """

        def outint(u):
            out = self.mesh.Boundaries('OuterCircle')
            s = ng.Integrate(u*ng.Conj(u), out, ng.BND).real
            return ng.sqrt(s)
        bdrnrms = y.applyfnl(outint)
        print('Mode boundary L² norm = %.1e' % np.max(bdrnrms))
        return bdrnrms

    def estimatepolypmldecay(self, Z, alpha):
        """
        Returns an estimate of mode boundary norm, per predicted decay of
        the frequency dependent PML for given Z and alpha.
        """

        decayrate = alpha * (self.Rout - self.R) + \
            self.R * Z.imag
        bdryval = np.exp(-decayrate) / np.sqrt(np.abs(Z)*np.pi/2)
        bdrnrm0 = bdryval*2*np.pi*self.Rout
        print('PML decay estimates boundary norm ~ %.1e'
              % max(bdrnrm0))
        return bdrnrm0
