"""Experimentos numéricos del motor físico.

Genera las figuras de docs/figuras/ y las tablas de data/resultados/ que se usan
en el README, el reporte QA y el paper:

  E1  Terreno: spline natural vs. polinomio de Lagrange (por qué splines)
  E2  Convergencia del spline (orden 4)
  E3  Convergencia de los integradores en un tiro con aire (órdenes 1, 1 y 4)
  E4  Energía: deriva sin aire y balance con aire (cuadratura)
  E5  Raíces: convergencia del instante de choque por método
  E6  Tunneling: porcentaje de tiros que atraviesan la aguja vs. h
  E7  Costo computacional por paso (requisito de tiempo real)

Ejecutar desde la raíz del repositorio:  python experimentos/experimentos.py
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from src.fisica.motor import Motor, Parametros  # noqa: E402
from src.fisica.terreno import Terreno, cargar_niveles  # noqa: E402
from src.numerics import integracion as I  # noqa: E402
from src.numerics import raices as R  # noqa: E402
from src.numerics.splines import SplineCubicoNatural  # noqa: E402

FIG = os.path.join(RAIZ, "docs", "figuras")
RES = os.path.join(RAIZ, "data", "resultados")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"euler": "#d62728", "euler_semi": "#ff7f0e", "rk4": "#1f77b4",
       "biseccion": "#2ca02c", "regula_falsi": "#9467bd", "secante": "#ff7f0e", "newton": "#1f77b4"}
NIVELES = cargar_niveles(os.path.join(RAIZ, "data", "niveles.json"))
RESUMEN = []


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, nombre), bbox_inches="tight")
    plt.close(fig)


def escribir_csv(nombre, cabecera, filas):
    with open(os.path.join(RES, nombre), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cabecera)
        w.writerows(filas)


def terreno(i):
    xs, ys = zip(*NIVELES[i]["puntos"])
    return Terreno(xs, ys)


def lagrange(xs, ys, x):
    """Polinomio interpolante de Lagrange (solo para comparar con el spline)."""
    total = np.zeros_like(x, dtype=float)
    for i in range(len(xs)):
        li = np.ones_like(x, dtype=float)
        for j in range(len(xs)):
            if j != i:
                li *= (x - xs[j]) / (xs[i] - xs[j])
        total += ys[i] * li
    return total


# ---------------------------------------------------------------- E1 terreno
def e1_terreno():
    T = terreno(0)
    x = np.linspace(0, 32, 1200)
    fig, ax = plt.subplots(2, 1, figsize=(8.5, 7.2))
    ax[0].plot(x, lagrange(T.xs, T.ys, x), color="#d62728", lw=1.5, label="Polinomio de Lagrange (grado 11)")
    ax[0].plot(x, T.altura(x), color="#2a7a2a", lw=2.2, label="Spline cúbico natural")
    ax[0].plot(T.xs, T.ys, "ko", ms=5, label="Puntos de control")
    ax[0].set_ylim(-4, 14); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
    ax[0].set_title("Mismos 12 puntos: el polinomio oscila (Runge)")
    ax[0].legend(fontsize=8, loc="upper right")
    # terreno con normales y curvatura
    k = T.curvatura(x)
    sc = ax[1].scatter(x, T.altura(x), c=k, cmap="coolwarm", s=4, vmin=-0.6, vmax=0.6)
    for xi in np.linspace(1, 31, 16):
        n = T.normal(xi); y0 = T.altura(xi)
        ax[1].annotate("", xy=(xi + 1.2 * n[0], y0 + 1.2 * n[1]), xytext=(xi, y0),
                       arrowprops=dict(arrowstyle="->", color="0.25", lw=0.9))
    ax[1].plot(T.xs, T.ys, "ko", ms=4)
    ax[1].set_ylim(1, 11); ax[1].set_aspect("equal"); ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("y (m)")
    ax[1].set_title("Normales (S') y curvatura (S'') del terreno")
    fig.colorbar(sc, ax=ax[1], label="curvatura κ (1/m)", shrink=0.8)
    guardar(fig, "e1_terreno_spline.png")
    sobre = float(np.min(lagrange(T.xs, T.ys, x)))
    RESUMEN.append(f"E1: con los 12 puntos del nivel 1, el polinomio de Lagrange baja hasta y = {sobre:.2f} m (debajo del suelo); el spline queda en [{T.altura(x).min():.2f}, {T.altura(x).max():.2f}] m. Longitud de arco del terreno (Simpson) = {T.longitud():.3f} m.")


# ------------------------------------------------------- E2 orden del spline
def e2_spline():
    f, df = np.sin, np.cos
    filas, ns, e0, e1 = [], [5, 10, 20, 40, 80, 160], [], []
    for n in ns:
        xs = np.linspace(0, np.pi, n + 1)
        s = SplineCubicoNatural(xs, f(xs))
        x = np.linspace(0.6, np.pi - 0.6, 4001)
        e0.append(np.max(np.abs(s(x) - f(x))))
        e1.append(np.max(np.abs(s.derivada(x) - df(x))))
    for i, n in enumerate(ns):
        o0 = math.log2(e0[i - 1] / e0[i]) if i else float("nan")
        o1 = math.log2(e1[i - 1] / e1[i]) if i else float("nan")
        filas.append([n, f"{e0[i]:.3e}", f"{o0:.2f}", f"{e1[i]:.3e}", f"{o1:.2f}"])
    escribir_csv("e2_spline_convergencia.csv", ["tramos", "error_S", "orden_S", "error_S'", "orden_S'"], filas)
    hs = np.pi / np.array(ns)
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.loglog(hs, e0, "o-", label="error en S(x)")
    ax.loglog(hs, e1, "s-", label="error en S'(x)")
    ax.loglog(hs, e0[0] * (hs / hs[0]) ** 4, "k:", label="pendiente 4")
    ax.loglog(hs, e1[0] * (hs / hs[0]) ** 3, "k--", lw=0.8, label="pendiente 3")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("separación entre nodos h"); ax.set_ylabel("error máximo")
    ax.set_title("Convergencia del spline (f = sen x)"); ax.legend(fontsize=8)
    guardar(fig, "e2_spline_convergencia.png")
    RESUMEN.append(f"E2: orden observado del spline ≈ {filas[-1][2]} en S y ≈ {filas[-1][4]} en S'.")


# --------------------------------------------------- E3 orden de integradores
def tiro_con_aire(k=0.015):
    p = Parametros(k_aire=k)
    m = Motor(terreno(0), p)
    return m.f_vuelo


def e3_integradores():
    f = tiro_con_aire()
    s0 = np.array([0.0, 4.0, 14.0, 12.0]); T = 2.0
    _, ref = I.integrar(f, s0, 0, T, 1e-4, "rk4")
    ref = ref[-1]
    hs = [1 / 15, 1 / 30, 1 / 60, 1 / 120, 1 / 240, 1 / 480, 1 / 960]
    filas, errs = [], {m: [] for m in I.METODOS}
    for h in hs:
        fila = [f"1/{round(1 / h)}"]
        for m in I.METODOS:
            _, ys = I.integrar(f, s0, 0, T, h, m)
            e = float(np.hypot(*(ys[-1, :2] - ref[:2])))
            errs[m].append(e); fila.append(f"{e:.3e}")
        filas.append(fila)
    # pendiente por mínimos cuadrados en log-log con los 4 primeros pasos (antes de
    # que RK4 llegue al error de redondeo)
    ordenes = {m: float(np.polyfit(np.log(hs[:4]), np.log(errs[m][:4]), 1)[0]) for m in I.METODOS}
    escribir_csv("e3_integradores.csv", ["h", "error_euler_m", "error_semi_m", "error_rk4_m"], filas)
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for m in I.METODOS:
        ax.loglog(hs, errs[m], "o-", color=COL[m], label=f"{I.NOMBRES[m]} (orden ≈ {ordenes[m]:.2f})")
    ax.set_xlabel("paso h (s)"); ax.set_ylabel("error de posición en t = 2 s (m)")
    ax.set_title("Tiro con resistencia del aire")
    ax.legend(fontsize=8)
    guardar(fig, "e3_convergencia_integradores.png")
    # error frente a la parábola exacta (sin aire)
    f0 = tiro_con_aire(0.0)
    _, ys = I.integrar(f0, s0, 0, T, 1 / 60, "rk4")
    exacta = np.array([14 * T, 4 + 12 * T - 9.81 * T * T / 2])
    e_par = float(np.hypot(*(ys[-1, :2] - exacta)))
    RESUMEN.append("E3: órdenes observados " + ", ".join(f"{I.NOMBRES[m]} {ordenes[m]:.2f}" for m in I.METODOS)
                   + f". Sin aire, RK4 con h = 1/60 coincide con la parábola exacta (error {e_par:.1e} m).")


# ------------------------------------------------------------ E4 energía
def e4_energia():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    # (a) sin aire y sin choques: oscilación de una pelota en un "cuenco" (rodando)
    #     mejor caso para ver la deriva: vuelo largo sin aire
    f = tiro_con_aire(0.0)
    s0 = np.array([0.0, 4.0, 6.0, 25.0]); h = 1 / 30
    for m in I.METODOS:
        ts, ys = I.integrar(f, s0, 0, 5.0, h, m)
        E = 0.5 * (ys[:, 2] ** 2 + ys[:, 3] ** 2) + 9.81 * ys[:, 1]
        ax[0].plot(ts, E - E[0], color=COL[m], label=I.NOMBRES[m])
    ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("E(t) − E(0)  (J/kg)")
    ax[0].set_title("Sin aire, h = 1/30 s: la energía debe ser constante"); ax[0].legend(fontsize=8)
    # (b) con aire: E(0) − E(t) = energía disipada = ∫ k|v|³ dt  (trapecio)
    k = 0.015
    f = tiro_con_aire(k)
    ts, ys = I.integrar(f, s0, 0, 5.0, 1 / 240, "rk4")
    v = np.hypot(ys[:, 2], ys[:, 3])
    E = 0.5 * v ** 2 + 9.81 * ys[:, 1]
    potencia = k * v ** 3
    disip = np.array([I.trapecio_muestras(ts[:i + 1], potencia[:i + 1]) for i in range(len(ts))])
    ax[1].plot(ts, E[0] - E, lw=2.4, color="#1f77b4", label="E(0) − E(t)  (simulación RK4)")
    ax[1].plot(ts, disip, "--", color="#d62728", label="∫ k|v|³ dt  (trapecio)")
    ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("J/kg"); ax[1].legend(fontsize=8)
    ax[1].set_title("Con aire: balance de energía")
    guardar(fig, "e4_energia.png")
    resid = float(np.max(np.abs(E[0] - E - disip)))
    RESUMEN.append(f"E4: el balance energía perdida = ∫k|v|³dt cierra con un residuo máximo de {resid:.1e} J/kg (de {disip[-1]:.1f} J/kg disipados).")
    escribir_csv("e4_balance_energia.csv", ["t", "E0_menos_E", "integral_disipada"],
                 [[f"{a:.4f}", f"{b:.6f}", f"{c:.6f}"] for a, b, c in zip(ts[::24], (E[0] - E)[::24], disip[::24])])


# ------------------------------------------------------------- E5 raíces
def e5_raices():
    plano = Terreno([0, 8, 16, 24, 32], [2, 2, 2, 2, 2])
    p = Parametros(k_aire=0.0)
    m = Motor(plano, p, h=1 / 30)
    m.colocar(4.0)
    m.lanzar(3.0, 9.0)
    # avanzar hasta el paso en que ocurre el choque
    s0, t0 = m.estado.copy(), 0.0
    while True:
        s1 = m._avanzar(s0, m.h)
        if m.holgura(s1) < 0:
            break
        s0, t0 = s1, t0 + m.h
    phi = lambda tau: m.holgura(m._avanzar(s0, tau))
    dphi = lambda tau: m._d_holgura(m._avanzar(s0, tau))
    y0 = m.registro.y[0] - 2 - 0.25
    t_exacto = (9 + math.sqrt(81 + 2 * 9.81 * y0)) / 9.81
    tau_ex = t_exacto - t0
    res = {"biseccion": R.biseccion(phi, 0, m.h, tol=1e-14),
           "regula_falsi": R.regula_falsi(phi, 0, m.h, tol=1e-14),
           "secante": R.secante(phi, 0, m.h, tol=1e-14),
           "newton": R.newton(phi, dphi, m.h, tol=1e-14)}
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    filas = []
    for k, r in res.items():
        err = [max(abs(x - tau_ex), 1e-17) for x in r.historial]
        ax.semilogy(range(1, len(err) + 1), err, "o-", ms=3, color=COL[k], label=f"{R.NOMBRES[k]} ({r.iteraciones} it.)")
        filas.append([R.NOMBRES[k], r.iteraciones, f"{abs(r.raiz - tau_ex):.2e}", f"{r.residuo:.2e}"])
    ax.set_xlabel("iteración"); ax.set_ylabel("|τ_k − τ*| (s)")
    ax.set_title("Instante del choque: convergencia de cada método")
    ax.legend(fontsize=8)
    guardar(fig, "e5_raices_convergencia.png")
    escribir_csv("e5_raices.csv", ["metodo", "iteraciones", "error_tau_s", "residuo_m"], filas)
    RESUMEN.append("E5: iteraciones para |τ − τ*| < 1e-14: " + ", ".join(f"{a} {b}" for a, b, *_ in filas) + ".")


# ------------------------------------------------------------ E6 tunneling
def e6_tunneling():
    T = terreno(1)
    rng = np.random.default_rng(7)
    tiros = [(rng.uniform(9, 22), rng.uniform(5, 15)) for _ in range(200)]
    hs = [1 / 240, 1 / 120, 1 / 60, 1 / 30, 1 / 20, 1 / 15]
    filas, pi, pc = [], [], []

    def cruza(m):
        """¿La pelota pasó al otro lado de la aguja sin haber chocado con ella?"""
        xmax = 0.0
        while m.t < 2.5 and m.modo == "vuelo":
            m.actualizar(m.h)
            xmax = max(xmax, m.estado[0])
            if any(14 < im.x < 16 for im in m.impactos):
                return False
        return xmax > 16.6

    def debe_chocar(vx, vy):
        """Referencia: con h muy chico y raíces, ¿choca con la aguja?"""
        m = Motor(T, h=1 / 2000, ccd=True); m.colocar(6.0); m.lanzar(vx, vy)
        while m.t < 2.5 and m.modo == "vuelo" and not m.impactos:
            m.actualizar(m.h)
        return bool(m.impactos) and 14 < m.impactos[0].x < 16

    validos = [t for t in tiros if debe_chocar(*t)]
    for h in hs:
        n_i = n_c = 0
        for vx, vy in validos:
            a = Motor(T, h=h, ccd=False); a.colocar(6.0); a.lanzar(vx, vy)
            b = Motor(T, h=h, ccd=True); b.colocar(6.0); b.lanzar(vx, vy)
            n_i += cruza(a); n_c += cruza(b)
        pi.append(100 * n_i / len(validos)); pc.append(100 * n_c / len(validos))
        filas.append([f"1/{round(1 / h)}", len(validos), f"{pi[-1]:.1f}", f"{pc[-1]:.1f}"])
    escribir_csv("e6_tunneling.csv", ["h", "tiros_que_deben_chocar", "atraviesan_sin_raices_%", "atraviesan_con_raices_%"], filas)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    etiquetas = [f[0] for f in filas]
    xx = np.arange(len(hs))
    ax[0].bar(xx - 0.2, pi, 0.4, color="#9467bd", label="Sin raíces (solo fin del paso)")
    ax[0].bar(xx + 0.2, pc, 0.4, color="#2ca02c", label="Con raíces (detección continua)")
    ax[0].set_xticks(xx, etiquetas); ax[0].set_xlabel("paso h (s)")
    ax[0].set_ylabel("% de tiros que atraviesan la aguja")
    ax[0].set_title(f"Tunneling en {len(validos)} tiros que deben chocar"); ax[0].legend(fontsize=8)
    # trayectorias de ejemplo
    x = np.linspace(4, 22, 800)
    ax[1].fill_between(x, 0, T.altura(x), color="#6b8e4e", alpha=0.7)
    for ccd, col, nom in ((False, "#9467bd", "sin raíces"), (True, "#2ca02c", "con raíces")):
        m = Motor(T, h=1 / 15, ccd=ccd); m.colocar(6.0); m.lanzar(15.0, 12.0)
        while m.t < 2.0 and m.modo == "vuelo":
            m.actualizar(m.h)
        ax[1].plot(m.registro.x, m.registro.y, "o-", ms=3, color=col, label=f"h = 1/15, {nom}")
    ax[1].set_xlim(4, 22); ax[1].set_ylim(0, 14); ax[1].set_aspect("equal")
    ax[1].set_title("Mismo tiro: la pelota sin raíces salta la aguja"); ax[1].legend(fontsize=8, loc="upper right")
    guardar(fig, "e6_tunneling.png")
    RESUMEN.append(f"E6: de {len(validos)} tiros que deben chocar con la aguja, sin raíces la atraviesan "
                   + ", ".join(f"{p:.0f} % (h={e})" for p, e in zip(pi, etiquetas))
                   + "; con raíces, " + ", ".join(f"{p:.0f} %" for p in pc) + ".")


# ------------------------------------------------------------ E7 costo
def e7_costo():
    T = terreno(0)
    filas = []
    for met in I.METODOS:
        for h in (1 / 240, 1 / 60):
            m = Motor(T, metodo=met, h=h); m.colocar(2.0); m.lanzar(16, 6)
            pasos = 0; t0 = time.perf_counter()
            while m.modo in ("vuelo", "rodando") and m.t < 10:
                m.actualizar(m.h); pasos += 1
            dt = time.perf_counter() - t0
            frame_ms = dt / pasos * 1000 * (1 / 60) / h
            filas.append([I.NOMBRES[met], f"1/{round(1 / h)}", pasos, f"{dt / pasos * 1e6:.1f}", f"{frame_ms:.2f}"])
    escribir_csv("e7_costo.csv", ["integrador", "h", "pasos", "us_por_paso", "ms_fisica_por_frame_60fps"], filas)
    peor = max(float(f[4]) for f in filas)
    RESUMEN.append(f"E7: la física más cara (RK4, h=1/240) usa {peor:.2f} ms por frame, muy por debajo de los 16.7 ms de 60 FPS.")


if __name__ == "__main__":
    for e in (e1_terreno, e2_spline, e3_integradores, e4_energia, e5_raices, e6_tunneling, e7_costo):
        t = time.perf_counter()
        e()
        print(f"{e.__name__}: {time.perf_counter() - t:.1f} s")
    with open(os.path.join(RES, "resumen.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(RESUMEN) + "\n")
    print("\n".join(RESUMEN))
