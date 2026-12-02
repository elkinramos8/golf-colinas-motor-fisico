"""Integración numérica, programada desde cero.

Dos usos en el motor físico:
1. Integración de EDO (el movimiento): Euler explícito, Euler semi-implícito y
   Runge-Kutta de 4.º orden (RK4) avanzan el estado [x, y, vx, vy] un paso h.
2. Cuadratura (integrales definidas): trapecio y Simpson compuestos. Se usan
   para medir la longitud de arco del terreno y la energía que disipa el aire
   (balance de energía).
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# 1. Integradores de EDO:  y' = f(t, y)
# ----------------------------------------------------------------------------
def paso_euler(f, t, y, h):
    """Euler explícito: y_{n+1} = y_n + h f(t_n, y_n). Orden 1. Una evaluación de f."""
    return y + h * f(t, y)


def paso_euler_semi(f, t, y, h):
    """Euler semi-implícito (simpléctico) para estados mecánicos [pos..., vel...].

    Primero actualiza la velocidad y con la velocidad NUEVA actualiza la
    posición. Sigue siendo de orden 1, pero conserva mucho mejor la energía
    que Euler explícito; es el integrador típico de los motores de videojuegos.
    """
    y = np.asarray(y, dtype=float)
    mitad = len(y) // 2
    a = f(t, y)[mitad:]                        # aceleraciones
    v_nueva = y[mitad:] + h * a
    p_nueva = y[:mitad] + h * v_nueva
    return np.concatenate([p_nueva, v_nueva])


def paso_rk4(f, t, y, h):
    """Runge-Kutta clásico de 4.º orden. Error local O(h^5), global O(h^4).

    k1 = f(t, y)
    k2 = f(t + h/2, y + h/2 k1)
    k3 = f(t + h/2, y + h/2 k2)
    k4 = f(t + h,   y + h k3)
    y_{n+1} = y_n + h/6 (k1 + 2k2 + 2k3 + k4)
    """
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


METODOS = {
    "euler": paso_euler,
    "euler_semi": paso_euler_semi,
    "rk4": paso_rk4,
}

NOMBRES = {"euler": "Euler", "euler_semi": "Euler semi-implícito", "rk4": "RK4"}


def integrar(f, y0, t0, tf, h, metodo="rk4"):
    """Integra y' = f(t, y) de t0 a tf con paso fijo h.

    Devuelve (ts, ys) con ys de forma (pasos+1, len(y0)). El último paso se
    recorta para terminar exactamente en tf.
    """
    if not (h > 0):
        raise ValueError("El paso h debe ser positivo")
    if tf < t0:
        raise ValueError("tf debe ser mayor o igual que t0")
    paso = METODOS[metodo]
    ts = [t0]
    ys = [np.asarray(y0, dtype=float)]
    t, y = t0, ys[0]
    while t < tf - 1e-12:
        hh = min(h, tf - t)
        y = paso(f, t, y, hh)
        t = t + hh
        ts.append(t)
        ys.append(y)
    return np.array(ts), np.array(ys)


# ----------------------------------------------------------------------------
# 2. Cuadratura compuesta:  integral de g(x) en [a, b]
# ----------------------------------------------------------------------------
def trapecio(g, a, b, n):
    """Regla del trapecio compuesta con n subintervalos. Error O(h^2)."""
    if n < 1:
        raise ValueError("n debe ser al menos 1")
    x = np.linspace(a, b, n + 1)
    y = np.asarray(g(x), dtype=float)
    h = (b - a) / n
    return h * (y[0] / 2 + y[1:-1].sum() + y[-1] / 2)


def simpson(g, a, b, n):
    """Regla de Simpson 1/3 compuesta con n subintervalos (n par). Error O(h^4)."""
    if n < 2 or n % 2:
        raise ValueError("n debe ser par y al menos 2")
    x = np.linspace(a, b, n + 1)
    y = np.asarray(g(x), dtype=float)
    h = (b - a) / n
    return h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])


def trapecio_muestras(t, y):
    """Trapecio sobre muestras (t_i, y_i) con paso no uniforme (p. ej., la energía
    disipada a lo largo de una simulación)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.sum((t[1:] - t[:-1]) * (y[1:] + y[:-1]) / 2))


def longitud_arco(spline, a, b, n=200):
    """Longitud de la curva y = S(x) entre a y b: integral de sqrt(1 + S'(x)^2), por Simpson."""
    return simpson(lambda x: np.sqrt(1 + spline.derivada(x) ** 2), a, b, n)
