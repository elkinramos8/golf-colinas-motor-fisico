"""Pruebas de integración de EDO y cuadratura."""
import numpy as np
import pytest

from src.numerics import integracion as I
from src.numerics.splines import SplineCubicoNatural

G = 9.81


def caida_libre(t, s):
    return np.array([s[2], s[3], 0.0, -G])


def oscilador(t, s):                              # x'' = -x
    return np.array([s[1], -s[0]])


def error_final(metodo, h, T=2.0):
    s0 = np.array([0.0, 0.0, 5.0, 12.0])
    _, ys = I.integrar(caida_libre, s0, 0, T, h, metodo)
    exacto_y = 12 * T - G * T ** 2 / 2
    return abs(ys[-1, 1] - exacto_y)


def test_rk4_exacto_en_tiro_parabolico():
    # la solución es un polinomio de grado 2: RK4 la reproduce sin error
    assert error_final("rk4", 0.1) < 1e-10


@pytest.mark.parametrize("metodo,orden", [("euler", 1), ("euler_semi", 1), ("rk4", 4)])
def test_orden_de_convergencia_oscilador(metodo, orden):
    errs = []
    for h in (0.02, 0.01, 0.005):
        _, ys = I.integrar(oscilador, np.array([1.0, 0.0]), 0, 2.0, h, metodo)
        errs.append(abs(ys[-1, 0] - np.cos(2.0)))
    obs = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    assert all(abs(o - orden) < 0.3 for o in obs)


def test_euler_semi_conserva_mejor_la_energia():
    def energia(ys):
        return 0.5 * (ys[:, 0] ** 2 + ys[:, 1] ** 2)
    _, ye = I.integrar(oscilador, np.array([1.0, 0.0]), 0, 50, 0.05, "euler")
    _, ys = I.integrar(oscilador, np.array([1.0, 0.0]), 0, 50, 0.05, "euler_semi")
    deriva_e = abs(energia(ye)[-1] - 0.5)
    deriva_s = np.max(np.abs(energia(ys) - 0.5))
    assert deriva_s < 0.05 < deriva_e


def test_paso_invalido():
    with pytest.raises(ValueError):
        I.integrar(oscilador, np.array([1.0, 0.0]), 0, 1, 0.0)
    with pytest.raises(ValueError):
        I.integrar(oscilador, np.array([1.0, 0.0]), 0, 1, -0.1)


def test_cuadraturas():
    assert abs(I.trapecio(lambda x: 3 * x + 2, 0, 2, 1) - 10) < 1e-12        # exacto en rectas
    assert abs(I.simpson(lambda x: x ** 3, 0, 2, 2) - 4) < 1e-12             # exacto en cúbicas
    assert abs(I.simpson(np.sin, 0, np.pi, 64) - 2) < 1e-7
    with pytest.raises(ValueError):
        I.simpson(np.sin, 0, 1, 3)                                            # n impar


def test_longitud_de_arco_de_una_recta():
    s = SplineCubicoNatural([0, 1, 2, 3], [0, 1, 2, 3])
    assert abs(I.longitud_arco(s, 0, 3) - 3 * np.sqrt(2)) < 1e-10
