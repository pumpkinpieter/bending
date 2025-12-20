import numpy as np
import matplotlib.pyplot as plt
from scipy.special import airy

# Global Variables #################

m, M = -5, 5                # find solutions on [m, M]
N = 10**5                   # number of data points
v = 2                       # v value
xs = np.linspace(m, M, N)   # x data points
dx = np.abs(xs[1] - xs[0])  # delta x


# General Functions ##############


def u1(x, Z, A1, B1, v):
    """Unbent center function."""
    X = np.sqrt(v**2 + Z**2)

    return A1 * np.cos(X * x) + B1 * np.sin(X * x)


def U0(x, C, Z):
    """Cladding function."""
    return C * np.exp(1j * Z * x)


def U1(x, Z, A1, B1, s, v):
    """Bent center function."""
    X2 = Z**2 + v ** 2
    Y = (s * x - X2) * s ** (-2/3)
    ai, _, bi, _ = airy(Y)
    return A1 * ai + B1 * bi


def unbent_func(x, Z, A0, B0, A1, B1, v):
    """Calculate numerical solution to unbent problem given coefficients and x range."""
    upper = U0(x[x > 1], A0, Z)
    inner = u1(x[np.abs(x) < 1], Z, A1, B1, v)
    lower = U0(-x[x <= -1], B0, Z)
    return np.hstack([lower, inner, upper])


def bent_func(x, Z, A0, B0, A1, B1, s, v):
    """Calculates numerical solution to bent problem given coefficients and x range."""
    upper = U0(x[x > 1], A0, Z)
    inner = U1(x[np.abs(x) < 1], Z, A1, B1, s, v)
    lower = U0(-x[x <= -1], B0, Z)
    return np.hstack([lower, inner, upper])


def plotlogf(f, rmin, rmax, imin, imax, *args, title='', levels=20, truncate=True, h=1):
    """Creates contour plot of complex function f on given range."""
    Xr = np.linspace(rmin, rmax, num=200)
    Xi = np.linspace(imin, imax, num=200)
    xr, xi = np.meshgrid(Xr, Xi)
    fx = f(xr, xi, *args)
    if truncate:
        fx[np.abs(fx) > h] = 1  # ignore large values to focus on roots
    fig = plt.figure(figsize=(8, 6))
    plt.contour(xr, xi, np.log(np.abs(fx)), levels=levels)
    plt.grid(True)
    plt.title(title)
    plt.gca().set_facecolor('grey')
    plt.colorbar()


def exp_norm(xs, ys, k, A, B):
    """Utilizes exact form of integral in cladding region to estimate norm of true solution given numerical
    estimate ys on range xs.  Useful for finding norm of whole function when only given function on
    smaller window (xs)."""

    dx = np.abs(xs[1] - xs[0])

    inner = np.sum(ys[np.abs(xs) < 1] ** 2) * dx
    outer = ((A**2 + B**2) / (2 * k)) * np.e**(-2 * k)

    return np.sqrt(inner + outer)


def bounds(*args):
    """Find max and min of inputs.  Mostly used for providing bounds for graphing."""
    m, M = np.min(args), np.max(args)
    return m, M

# Unbent Functions ############


def unbent_det(zr, zi):
    zr = np.array(zr)
    zi = np.array(zi)
    z = zr + 1j * zi
    npts = len(z.flatten())

    z = np.reshape(z, (npts,))
    xx = v*v + z*z
    x = np.sqrt(xx)  # currently trying positive root

    det = 2 * (x * np.sin(x) + 1j * z * np.cos(x)) * \
        (1j * z * np.sin(x) - x * np.cos(x))
    fd = np.reshape(det, zr.shape)
    return fd


def unbent_det_z(Z):
    zr, zi = Z.real, Z.imag
    return unbent_det(zr, zi)


def unbent_coeffs(z):
    x = np.sqrt(v*v + z*z)
    A1 = -1j * z * np.sin(x) + x * np.cos(x)
    B1 = 1j * z * np.cos(x) + x * np.sin(x)
    A0 = np.exp(-1j*z) * (A1 * np.cos(x) + B1 * np.sin(x))
    B0 = np.exp(-1j*z) * (A1 * np.cos(x) - B1 * np.sin(x))
    return A0, B0, A1, B1


def unbent_root_solve(x, Z, graphs=True):
    """Numerically find solution to unbent ODE on x with root Z.  Solution is scaled such that
    entire function would have norm one."""

    A0, B0, A1, B1 = unbent_coeffs(Z)

    ys = unbent_func(x, Z, A0, B0, A1, B1, v).real
    norm = exp_norm(x, ys, (-1j * Z).real, A0.real, B0.real)

    if graphs:
        l, L = bounds(ys/norm)
        plt.plot(x, ys/norm)
        plt.title("Unbent mode for root Z = %.2f + %.2f i" % (Z.real, Z.imag))
        plt.vlines(-1, l, L, 'r', linestyle='dotted')
        plt.vlines(1, l, L, 'r', linestyle='dotted')

    return ys/norm

# Bent Functions ##############


def bent_det(zr, zi, s=2):
    zr = np.array(zr)
    zi = np.array(zi)
    z = zr + 1j * zi
    npts = len(zr.flatten())

    z = np.reshape(z, (npts,))
    xx = v*v + z*z
    yr = (s - xx)/s**(2/3)
    yl = -(s + xx)/s**(2/3)

    rai, raip, rbi, rbip = airy(yr)
    lai, laip, lbi, lbip = airy(yl)
    iZ = 1j * z

    E1 = (s**(1/3) * raip - iZ * rai) * (iZ * lbi + s**(1/3) * lbip)
    E2 = (iZ * lai + s**(1/3) * laip) * (s**(1/3) * rbip - iZ * rbi)

    det = (E1 - E2)
    fd = np.reshape(det, zr.shape)
    return fd


def bent_det_z(Z, s):
    """Bent determinant 1 complex variable."""
    zr, zi = Z.real, Z.imag
    return bent_det(zr, zi, s)


def bent_coeffs(z, s):
    xx = v*v + z*z
    yr = (s - xx)/s**(2/3)
    yl = -(s + xx)/s**(2/3)

    rai, raip, rbi, rbip = airy(yr)
    lai, laip, lbi, lbip = airy(yl)
    iZ = 1j * z
    emiZ = np.exp(-1j*z)

    A1 = -iZ * rbi + s**(1/3) * rbip
    B1 = iZ * rai - s**(1/3) * raip
    A0 = emiZ * (A1 * rai + B1 * rbi)
    B0 = emiZ * (A1 * lai + B1 * lbi)

    return A0, B0, A1, B1


def bent_root_solve(x, Z, s, graphs=True):
    """Numerically find solution to bent ODE on x with pure imaginary root Z = bi and
    bending parameter s.  Solution is scaled such that entire function would have norm one."""

    if np.abs(Z.real) > 10 ** - 8:
        print("Root appears to have non-zero real part. This will be discarded if you use this function.\
 You may wish to use bent_root_solve_complex.")

    Z = 0 + 1j * Z.imag
    A0, B0, A1, B1 = np.array(bent_coeffs(Z, s)).real

    ys = bent_func(x, Z, A0, B0, A1, B1, s, v).real
    norm = exp_norm(x, ys, Z.imag, A0, B0)
    ys = ys/norm

    if graphs:
        l, L = bounds(ys)
        plt.plot(x, ys)
        plt.title("Mode for root Z = %.2f + %.2f i, s = %.1f" %
                  (Z.real, Z.imag, s))
        plt.vlines(-1, l, L, 'r', linestyle='dotted')
        plt.vlines(1, l, L, 'r', linestyle='dotted')

    return ys


def bent_root_solve_complex(x, Z, s, graphs=True):
    """Numerically find a solution to bent ODE on x with complex root\
 Z = a + bi and bending parameter s."""
    if np.abs(Z.real) < 10 ** - 8:
        print("Root has very small real part.  You may want to use \
bent_root_solve.")

    A0, B0, A1, B1 = bent_coeffs(Z, s)

    ys = bent_func(x, Z, A0, B0, A1, B1, s, v)

    if graphs:
        intensities = (ys * ys.conjugate()).real
        l, L = bounds(intensities)
        plt.plot(x, intensities)
        plt.title("Intensity of Mode for root Z = %.2f + %.2f i, s = %.1f" %
                  (Z.real, Z.imag, s))
        plt.vlines(-1, l, L, 'r', linestyle='dotted')
        plt.vlines(1, l, L, 'r', linestyle='dotted')

    return ys



