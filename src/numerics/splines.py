"""Splines cúbicos naturales, programados desde cero.

Un spline cúbico es una función definida por tramos: entre cada par de nodos
(x_i, y_i) y (x_{i+1}, y_{i+1}) se usa un polinomio de grado 3, y en los nodos
interiores se exige que coincidan el valor, la primera y la segunda derivada.
En el juego se usa para dibujar el terreno (colinas suaves) a partir de unos
pocos puntos de control, y sus derivadas dan la pendiente y la curvatura.

Construcción: las incógnitas son las segundas derivadas M_i en los nodos. Las
condiciones de continuidad dan un sistema lineal TRIDIAGONAL, que se resuelve
con el algoritmo de Thomas en O(n). Spline natural: M_0 = M_n = 0.
"""
from __future__ import annotations

import numpy as np


def resolver_tridiagonal(a, b, c, d):
    """Resuelve un sistema tridiagonal con el algoritmo de Thomas.

    Parámetros
    ----------
    a : subdiagonal (longitud n, a[0] no se usa)
    b : diagonal principal (longitud n)
    c : superdiagonal (longitud n, c[-1] no se usa)
    d : lado derecho (longitud n)

    Devuelve el vector x (longitud n). Complejidad: O(n) tiempo y memoria.
    Lanza ValueError si aparece un pivote nulo (sistema singular).
    """
    n = len(b)
    cp = np.zeros(n)
    dp = np.zeros(n)
    if abs(b[0]) < 1e-14:
        raise ValueError("Pivote nulo en el sistema tridiagonal")
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):                      # eliminación hacia adelante
        den = b[i] - a[i] * cp[i - 1]
        if abs(den) < 1e-14:
            raise ValueError("Pivote nulo en el sistema tridiagonal")
        cp[i] = c[i] / den if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):             # sustitución hacia atrás
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


class SplineCubicoNatural:
    """Spline cúbico natural que pasa por los puntos (xs, ys).

    Uso:
        s = SplineCubicoNatural([0, 1, 2], [0, 1, 0])
        s(0.5), s.derivada(0.5), s.segunda(0.5), s.curvatura(0.5)
    """

    def __init__(self, xs, ys):
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        if xs.ndim != 1 or xs.shape != ys.shape:
            raise ValueError("xs e ys deben ser vectores del mismo tamaño")
        if len(xs) < 3:
            raise ValueError("Se necesitan al menos 3 puntos de control")
        if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
            raise ValueError("Los puntos de control contienen NaN o infinito")
        if np.any(np.diff(xs) <= 0):
            raise ValueError("Las x de los puntos de control deben ser estrictamente crecientes")
        self.xs, self.ys = xs, ys
        self.h = np.diff(xs)
        self.M = self._segundas_derivadas()

    def _segundas_derivadas(self):
        """Arma y resuelve el sistema tridiagonal para M_1..M_{n-1}."""
        h, y = self.h, self.ys
        n = len(self.xs) - 1                    # número de tramos
        m = n - 1                                # incógnitas interiores
        M = np.zeros(n + 1)
        if m == 0:
            return M
        a = np.zeros(m); b = np.zeros(m); c = np.zeros(m); d = np.zeros(m)
        for k in range(m):
            i = k + 1
            a[k] = h[i - 1]
            b[k] = 2.0 * (h[i - 1] + h[i])
            c[k] = h[i]
            d[k] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
        M[1:n] = resolver_tridiagonal(a, b, c, d)   # M_0 = M_n = 0 (natural)
        return M

    def _tramo(self, x):
        i = np.searchsorted(self.xs, x, side="right") - 1
        return np.clip(i, 0, len(self.xs) - 2)

    def __call__(self, x):
        """Valor S(x). Acepta escalares o arreglos."""
        x = np.asarray(x, dtype=float)
        i = self._tramo(x)
        xi, xi1, h = self.xs[i], self.xs[i + 1], self.h[i]
        Mi, Mi1 = self.M[i], self.M[i + 1]
        A, B = xi1 - x, x - xi
        r = (Mi * A**3 + Mi1 * B**3) / (6 * h) \
            + (self.ys[i] / h - Mi * h / 6) * A + (self.ys[i + 1] / h - Mi1 * h / 6) * B
        return float(r) if r.ndim == 0 else r

    def derivada(self, x):
        """Primera derivada S'(x): la pendiente del terreno."""
        x = np.asarray(x, dtype=float)
        i = self._tramo(x)
        xi, xi1, h = self.xs[i], self.xs[i + 1], self.h[i]
        Mi, Mi1 = self.M[i], self.M[i + 1]
        A, B = xi1 - x, x - xi
        r = (-Mi * A**2 + Mi1 * B**2) / (2 * h) \
            - (self.ys[i] / h - Mi * h / 6) + (self.ys[i + 1] / h - Mi1 * h / 6)
        return float(r) if r.ndim == 0 else r

    def segunda(self, x):
        """Segunda derivada S''(x): lineal en cada tramo."""
        x = np.asarray(x, dtype=float)
        i = self._tramo(x)
        h = self.h[i]
        r = (self.M[i] * (self.xs[i + 1] - x) + self.M[i + 1] * (x - self.xs[i])) / h
        return float(r) if r.ndim == 0 else r

    def curvatura(self, x):
        """Curvatura con signo k = S'' / (1 + S'^2)^(3/2)."""
        d1 = self.derivada(x)
        return self.segunda(x) / (1 + d1 * d1) ** 1.5
