"""Pruebas del módulo de splines (interpolación)."""
import numpy as np
import pytest

from src.numerics.splines import SplineCubicoNatural, resolver_tridiagonal


def test_thomas_igual_a_eliminacion_densa():
    rng = np.random.default_rng(0)
    n = 30
    a, c = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    b = 4 + rng.uniform(0, 1, n)                     # diagonal dominante
    d = rng.uniform(-5, 5, n)
    x = resolver_tridiagonal(a, b, c, d)
    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    assert np.allclose(A @ x, d, atol=1e-12)        # residuo A·x − b ≈ 0


def test_thomas_pivote_nulo():
    with pytest.raises(ValueError):
        resolver_tridiagonal(np.zeros(3), np.zeros(3), np.zeros(3), np.ones(3))


def test_pasa_por_los_nodos():
    xs = np.array([0, 1, 2.5, 4, 6])
    ys = np.array([1, 3, 2, 5, 4])
    s = SplineCubicoNatural(xs, ys)
    assert np.allclose(s(xs), ys, atol=1e-12)


def test_condicion_natural_y_continuidad():
    xs = np.linspace(0, 10, 8)
    s = SplineCubicoNatural(xs, np.sin(xs))
    assert abs(s.segunda(xs[0])) < 1e-12 and abs(s.segunda(xs[-1])) < 1e-12
    for xi in xs[1:-1]:                              # S, S' y S'' continuas en los nodos
        e = 1e-9
        assert abs(s(xi - e) - s(xi + e)) < 1e-7
        assert abs(s.derivada(xi - e) - s.derivada(xi + e)) < 1e-6
        assert abs(s.segunda(xi - e) - s.segunda(xi + e)) < 1e-6


def test_reproduce_una_recta():
    xs = np.linspace(0, 5, 6)
    s = SplineCubicoNatural(xs, 2 * xs + 1)
    x = np.linspace(0, 5, 101)
    assert np.allclose(s(x), 2 * x + 1, atol=1e-12)
    assert np.allclose(s.derivada(x), 2, atol=1e-12)


def test_orden_de_convergencia_cerca_de_4():
    f = lambda x: np.sin(x)
    errores = []
    for n in (10, 20, 40, 80):
        xs = np.linspace(0, np.pi, n + 1)
        s = SplineCubicoNatural(xs, f(xs))
        x = np.linspace(0.5, np.pi - 0.5, 2001)       # lejos de los extremos
        errores.append(np.max(np.abs(s(x) - f(x))))
    ordenes = np.log2(np.array(errores[:-1]) / np.array(errores[1:]))
    assert np.all(ordenes > 3.5)


@pytest.mark.parametrize("xs,ys", [
    ([0, 1], [0, 1]),                    # muy pocos puntos
    ([0, 2, 1], [0, 1, 2]),              # x desordenadas
    ([0, 1, 1], [0, 1, 2]),              # x repetidas
    ([0, 1, 2], [0, np.nan, 2]),         # dato corrupto
])
def test_entradas_invalidas(xs, ys):
    with pytest.raises(ValueError):
        SplineCubicoNatural(xs, ys)



def test_nodos_casi_repetidos_siguen_bien_condicionados():
    """Nodos separados 1e-6 m junto a tramos de 4 m: como la matriz del spline es
    diagonalmente dominante, sigue bien condicionada y el residuo es mínimo."""
    xs = np.array([0, 4, 4 + 1e-6, 8, 12, 16])
    ys = np.array([1, 2, 2.000001, 3, 2, 1])
    s = SplineCubicoNatural(xs, ys)
    h, m = s.h, len(xs) - 2
    A = np.zeros((m, m)); d = np.zeros(m)
    for k in range(m):
        i = k + 1
        A[k, k] = 2 * (h[i - 1] + h[i])
        if k > 0:
            A[k, k - 1] = h[i - 1]
        if k < m - 1:
            A[k, k + 1] = h[i]
        d[k] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    assert np.linalg.cond(A) < 10
    assert np.linalg.norm(A @ s.M[1:-1] - d) / np.linalg.norm(d) < 1e-12
    assert np.allclose(s(xs), ys, atol=1e-9)


def test_thomas_estable_con_matriz_mal_condicionada():
    """Laplaciano 1D de 4000 incógnitas (cond ≈ 6.5e6): Thomas mantiene un
    residuo relativo del orden del épsilon de máquina."""
    n = 4000
    a = -np.ones(n); b = 2 * np.ones(n); c = -np.ones(n)
    x_real = np.sin(np.linspace(0, 3, n))
    d = b * x_real
    d[1:] += a[1:] * x_real[:-1]
    d[:-1] += c[:-1] * x_real[1:]
    x = resolver_tridiagonal(a, b, c, d)
    Ax = b * x
    Ax[1:] += a[1:] * x[:-1]
    Ax[:-1] += c[:-1] * x[1:]
    assert np.linalg.norm(Ax - d) / np.linalg.norm(d) < 1e-12
    assert np.max(np.abs(x - x_real)) < 1e-6
