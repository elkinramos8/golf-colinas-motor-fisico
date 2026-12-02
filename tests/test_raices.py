"""Pruebas de los métodos de raíces."""
import math

import pytest

from src.numerics import raices as R

f = lambda x: x * x - 2
df = lambda x: 2 * x


@pytest.mark.parametrize("fn", [R.biseccion, R.regula_falsi])
def test_cerrados(fn):
    r = fn(f, 0, 2, tol=1e-12)
    assert r.convergio and abs(r.raiz - math.sqrt(2)) < 1e-9


def test_secante_y_newton():
    assert abs(R.secante(f, 1, 2).raiz - math.sqrt(2)) < 1e-10
    assert abs(R.newton(f, df, 1).raiz - math.sqrt(2)) < 1e-10


def test_velocidades_de_convergencia():
    it_b = R.biseccion(f, 0, 2, tol=1e-12).iteraciones
    it_s = R.secante(f, 1, 2, tol=1e-12).iteraciones
    it_n = R.newton(f, df, 1, tol=1e-12).iteraciones
    assert it_n <= it_s < it_b                      # cuadrática < superlineal < lineal


def test_biseccion_sin_cambio_de_signo():
    with pytest.raises(ValueError):
        R.biseccion(f, 2, 3)


def test_newton_derivada_nula_no_revienta():
    r = R.newton(lambda x: x * x + 1, lambda x: 2 * x, 0.0)
    assert not r.convergio


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        R.biseccion(f, 0, 2, tol=0)
