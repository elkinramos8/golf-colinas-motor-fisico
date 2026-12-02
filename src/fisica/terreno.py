"""Terreno del juego: una curva y = S(x) definida por un spline cúbico natural."""
from __future__ import annotations

import json

import numpy as np

from src.numerics.integracion import longitud_arco
from src.numerics.splines import SplineCubicoNatural


class Terreno:
    """Colinas suaves a partir de puntos de control.

    El spline da todo lo que el motor necesita del suelo:
      altura(x)    -> S(x)            dónde está el suelo
      pendiente(x) -> S'(x)           dirección de la tangente (rebote)
      curvatura(x) -> S''/(1+S'^2)^1.5  si la pelota se despega en una cresta
    """

    def __init__(self, xs, ys, ancho=32.0, alto=18.0):
        self.ancho, self.alto = float(ancho), float(alto)
        self.xs = np.array(xs, dtype=float)
        self.ys = np.array(ys, dtype=float)
        self._validar(self.xs, self.ys)
        self.spline = SplineCubicoNatural(self.xs, self.ys)

    def _validar(self, xs, ys):
        if len(xs) < 3:
            raise ValueError("El terreno necesita al menos 3 puntos de control")
        if xs[0] > 0 or xs[-1] < self.ancho:
            raise ValueError("Los puntos de control deben cubrir todo el ancho del mundo")
        if np.any(ys < 0) or np.any(ys > self.alto):
            raise ValueError("Las alturas deben estar entre 0 y el alto del mundo")

    # --- consultas -------------------------------------------------------
    def altura(self, x):
        return self.spline(x)

    def pendiente(self, x):
        return self.spline.derivada(x)

    def curvatura(self, x):
        return self.spline.curvatura(x)

    def normal(self, x):
        """Vector normal unitario hacia arriba en x."""
        m = self.pendiente(x)
        nrm = np.hypot(1.0, m)
        return np.array([-m / nrm, 1.0 / nrm])

    def tangente(self, x):
        """Vector tangente unitario hacia la derecha en x."""
        m = self.pendiente(x)
        nrm = np.hypot(1.0, m)
        return np.array([1.0 / nrm, m / nrm])

    def longitud(self, a=None, b=None):
        """Longitud de arco del terreno (Simpson)."""
        a = self.xs[0] if a is None else a
        b = self.xs[-1] if b is None else b
        return longitud_arco(self.spline, a, b)

    # --- edición -----------------------------------------------------------
    def mover_punto(self, i, x, y):
        """Mueve el punto de control i. Los extremos solo se mueven en y.
        Rechaza (ValueError) un movimiento que desordene las x o salga del mundo."""
        xs, ys = self.xs.copy(), self.ys.copy()
        if 0 < i < len(xs) - 1:
            if not (xs[i - 1] + 0.3 < x < xs[i + 1] - 0.3):
                raise ValueError("El punto no puede pasar a sus vecinos")
            xs[i] = x
        ys[i] = min(max(y, 0.3), self.alto - 2.0)
        self._validar(xs, ys)
        self.spline = SplineCubicoNatural(xs, ys)
        self.xs, self.ys = xs, ys

    def muestras(self, n=400):
        x = np.linspace(0, self.ancho, n)
        return x, self.altura(x)


def cargar_niveles(ruta):
    """Lee un archivo JSON de niveles. Lanza ValueError con un mensaje claro si
    el archivo está mal formado."""
    try:
        with open(ruta, encoding="utf-8") as fh:
            datos = json.load(fh)
    except FileNotFoundError:
        raise ValueError(f"No existe el archivo {ruta}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON mal formado en {ruta}: {e}") from None
    niveles = datos.get("niveles") if isinstance(datos, dict) else None
    if not niveles:
        raise ValueError("El archivo no tiene la lista 'niveles'")
    for k, n in enumerate(niveles):
        for campo in ("nombre", "puntos", "inicio", "hoyo"):
            if campo not in n:
                raise ValueError(f"Nivel {k + 1}: falta el campo '{campo}'")
    return niveles
