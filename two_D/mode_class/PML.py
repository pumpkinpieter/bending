#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 16 20:54:22 2022

@author: pv
"""
import ngsolve as ng
from ngsolve import x as xh
from ngsolve import y as yh


class PML_builder():
    """Given geometry, builds on pml.  Also contains methods to define PML
    functions (via ngsolve coefficient functions.)"""

    def __init__(self, a, b, c):

        # self.R_fiber = self.r_fiber / self.scale
        # T_buffer = self.t_buffer / self.scale
        # T_outer = self.t_outer / self.scale

        # if T_buffer == 0 and self.pml_type == 'square':
        #     T_buffer = self.min_square_buffer * self.R_fiber

        # self.R = self.R_fiber + T_buffer
        # self.Rout = self.R + T_outer

        # buffer_domain = self.material_dict['buffer']['domain']
        # outer_domain = self.material_dict['Outer']['domain']

        # self.add_pml(self.pml_type, buffer_domain, outer_domain)
        super(PML_builder, self).__init__(a, b, c)

    # def add_pml(self, pml_type, buffer_domain, outer_domain):
    #     """Add pml to geometry."""

    #     if pml_type == 'radial':

    #         if self.R_fiber == self.R:  # No buffer layer

    #             self.geo.AddCircle(c=(0, 0), r=self.Rout,
    #                                leftdomain=outer_domain,
    #                                bc="OuterCircle")

    #         else:  # Buffer layer

    #             self.geo.AddCircle(c=(0, 0), r=self.R,
    #                                leftdomain=buffer_domain,
    #                                rightdomain=outer_domain,
    #                                bc='buffer_pml_interface')
    #             self.geo.AddCircle(c=(0, 0), r=self.Rout,
    #                                leftdomain=outer_domain,
    #                                bc="OuterCircle")

    #     elif pml_type == 'square':

    #         self.geo.AddRectangle((-self.R, -self.R),
    #                               (self.R, self.R),
    #                               leftdomain=buffer_domain,
    #                               rightdomain=outer_domain,
    #                               bc='buffer_pml_interface')
    #         self.geo.AddRectangle((-self.Rout, -self.Rout),
    #                               (self.Rout, self.Rout),
    #                               leftdomain=outer_domain,
    #                               bc='OuterCircle')
    #     else:
    #         raise NotImplementedError('PML type must be square or radial')

        # R_bend = 400 * self.R_fiber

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

    def radial_pml_functions(self, alpha):
        """Create necessary functions for radial pml."""
        R_pml = self.R

        # Original radial variable ρ
        ρh = ng.sqrt(xh**2 + yh**2)

        # Radial PML function ρ(ρh)
        ρ = (1 + alpha) * (ρh - R_pml) + R_pml

        # Derivative of Radial PML function w/r/t radial variable ρ
        dρdρh = 1 + alpha

        # Mapped x and y variables (imaginary)
        x = ρ * xh / ρh
        y = ρ * yh / ρh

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
            dFxdx, dFxdy, dFydx, dFydy = self.field_gradient(F, space,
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

        return {'curl_radial_pml': curl_radial_pml,
                'grad_radial_pml': grad_radial_pml,
                'Jacobian_radial': Jac_radial,
                'Jacobian_radial_inv_trans': Jac_radial_inv_trans,
                'determinant_radial_pml': det_radial,
                'x_pml': x,
                'y_pml': y
                }

    def square_pml_functions(self, alpha, alpha_vert=None, R_bend=None):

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
            if not boundary:
                return Jac_square_inv_trans * ng.grad(f)
            else:
                return Jac_square_inv_trans * ng.grad(f).Trace()

        return {'curl_pml': curl_square_pml,
                'grad_pml': grad_square_pml,
                'Jacobian': Jac_square,
                'Jacobian_inv_trans': Jac_square_inv_trans,
                'determinant_pml': det_square,
                'x_pml': r_square,
                'y_pml': y_square
                }
