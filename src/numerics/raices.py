"""Búsqueda de raíces, programada desde cero.

En el motor físico se usan para encontrar el INSTANTE EXACTO del choque: si la
pelota está sobre el suelo al inicio del paso y debajo al final, la función
"holgura(τ) = altura de la pelota − altura del terreno − radio" cambia de signo
y tiene una raíz τ* en el intervalo. Encontrarla evita que la pelota atraviese
el terreno (tunneling) y hace que el rebote ocurra en el punto correcto.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ResultadoRaiz:
    raiz: float
    iteraciones: int
    convergio: bool
    residuo: float
    historial: list = field(default_factory=list)   # aproximaciones sucesivas


def _validar(tol, max_iter):
    if not (tol > 0):
        raise ValueError("La tolerancia debe ser positiva")
    if max_iter < 1:
        raise ValueError("max_iter debe ser al menos 1")


def biseccion(f, a, b, tol=1e-10, max_iter=100):
    """Bisección. Requiere f(a)·f(b) <= 0. Convergencia lineal garantizada:
    el intervalo se reduce a la mitad en cada iteración."""
    _validar(tol, max_iter)
    fa, fb = f(a), f(b)
    if fa == 0:
        return ResultadoRaiz(a, 0, True, 0.0, [a])
    if fb == 0:
        return ResultadoRaiz(b, 0, True, 0.0, [b])
    if fa * fb > 0:
        raise ValueError("f(a) y f(b) deben tener signos opuestos")
    hist = []
    for k in range(1, max_iter + 1):
        m = (a + b) / 2
        fm = f(m)
        hist.append(m)
        if fm == 0 or (b - a) / 2 < tol:
            return ResultadoRaiz(m, k, True, abs(fm), hist)
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    m = (a + b) / 2
    return ResultadoRaiz(m, max_iter, False, abs(f(m)), hist)


def regula_falsi(f, a, b, tol=1e-10, max_iter=100):
    """Falsa posición con la modificación de Illinois (evita que un extremo se
    quede fijo). Mantiene la raíz encerrada como la bisección, pero converge
    casi tan rápido como la secante."""
    _validar(tol, max_iter)
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) y f(b) deben tener signos opuestos")
    hist, lado = [], 0
    c = a
    for k in range(1, max_iter + 1):
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        hist.append(c)
        if abs(fc) < tol or abs(b - a) < tol:
            return ResultadoRaiz(c, k, True, abs(fc), hist)
        if fa * fc < 0:
            b, fb = c, fc
            if lado == -1:
                fa /= 2
            lado = -1
        else:
            a, fa = c, fc
            if lado == 1:
                fb /= 2
            lado = 1
    return ResultadoRaiz(c, max_iter, False, abs(f(c)), hist)


def secante(f, x0, x1, tol=1e-10, max_iter=50):
    """Secante: Newton con la derivada aproximada por dos puntos.
    Convergencia superlineal (orden ≈ 1.618), no necesita derivada."""
    _validar(tol, max_iter)
    f0, f1 = f(x0), f(x1)
    hist = [x1]
    for k in range(1, max_iter + 1):
        if f1 == f0:
            return ResultadoRaiz(x1, k, False, abs(f1), hist)
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        hist.append(x2)
        x0, f0 = x1, f1
        x1, f1 = x2, f(x2)
        if abs(x1 - x0) < tol or abs(f1) < tol:
            return ResultadoRaiz(x1, k, True, abs(f1), hist)
    return ResultadoRaiz(x1, max_iter, False, abs(f1), hist)


def newton(f, df, x0, tol=1e-10, max_iter=50):
    """Newton-Raphson: x_{k+1} = x_k − f(x_k)/f'(x_k). Convergencia cuadrática
    cerca de la raíz; puede divergir si la derivada es casi cero."""
    _validar(tol, max_iter)
    x = x0
    hist = [x]
    for k in range(1, max_iter + 1):
        fx, dfx = f(x), df(x)
        if dfx == 0:
            return ResultadoRaiz(x, k, False, abs(fx), hist)
        x_nuevo = x - fx / dfx
        hist.append(x_nuevo)
        if abs(x_nuevo - x) < tol:
            return ResultadoRaiz(x_nuevo, k, True, abs(f(x_nuevo)), hist)
        x = x_nuevo
    return ResultadoRaiz(x, max_iter, False, abs(f(x)), hist)


METODOS = ("biseccion", "regula_falsi", "secante", "newton")
NOMBRES = {"biseccion": "Bisección", "regula_falsi": "Regula falsi",
           "secante": "Secante", "newton": "Newton"}
