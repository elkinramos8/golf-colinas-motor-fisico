"""Pruebas del motor físico (integración de los tres módulos)."""
import math

import numpy as np
import pytest

from src.fisica.motor import Motor, Parametros
from src.fisica.terreno import Terreno, cargar_niveles

PLANO = Terreno([0, 8, 16, 24, 32], [2, 2, 2, 2, 2])


def motor_plano(**kw):
    p = Parametros(k_aire=0.0, restitucion=0.8, friccion=0.0, v_rodar=0.5)
    m = Motor(PLANO, p, **kw)
    m.colocar(4.0)
    return m


@pytest.mark.parametrize("raiz", ["biseccion", "regula_falsi", "secante", "newton"])
def test_instante_de_impacto_igual_al_analitico(raiz):
    m = motor_plano(metodo="rk4", metodo_raiz=raiz, h=1 / 60)
    vy = 9.0
    m.lanzar(3.0, vy)
    while not m.impactos:
        m.actualizar(m.h)
    y0 = m.registro.y[0] - 2 - m.p.radio
    t_exacto = (vy + math.sqrt(vy ** 2 + 2 * 9.81 * y0)) / 9.81
    assert abs(m.impactos[0].t - t_exacto) < 1e-7


def test_nunca_penetra_el_suelo_con_raices():
    m = motor_plano(h=1 / 30)
    m.lanzar(6.0, 14.0)
    peor = 0.0
    while m.modo == "vuelo" and m.t < 10:
        m.actualizar(m.h)
        peor = min(peor, m.holgura(m.estado))
    assert peor > -1e-6


def test_restitucion_altura_del_rebote():
    m = motor_plano(h=1 / 240)
    m.lanzar(0.0001, 10.0)
    alturas, subiendo = [], True
    while len(alturas) < 2 and m.t < 10:
        m.actualizar(m.h)
        if subiendo and m.estado[3] < 0:
            alturas.append(m.estado[1] - 2 - m.p.radio); subiendo = False
        if m.estado[3] > 0:
            subiendo = True
    assert abs(alturas[1] / alturas[0] - 0.8 ** 2) < 0.01     # h2/h1 = e²


def test_conservacion_de_energia_sin_aire_rk4():
    m = motor_plano(h=1 / 120)
    m.p.restitucion = 1.0
    m.lanzar(3.0, 8.0)
    e0 = m.energia()
    while not m.impactos:
        m.actualizar(m.h)
    assert abs(m.energia() - e0) < 1e-6


def test_tunneling_sin_raices_y_con_raices():
    """Con h = 1/15 s la pelota sin raíces salta la aguja de un paso a otro;
    con raíces, el muestreo + bisección encuentra el choque en la aguja."""
    n = cargar_niveles("data/niveles.json")[1]
    xs, ys = zip(*n["puntos"])
    T = Terreno(xs, ys)
    tiro = (15.0, 12.0)
    ingenuo = Motor(T, metodo="rk4", h=1 / 15, ccd=False); ingenuo.colocar(6.0)
    ingenuo.lanzar(*tiro)
    x_max = 0.0
    while ingenuo.t < 2.5 and ingenuo.modo == "vuelo":
        ingenuo.actualizar(ingenuo.h)
        x_max = max(x_max, ingenuo.estado[0])
    seguro = Motor(T, metodo="rk4", h=1 / 15, ccd=True); seguro.colocar(6.0)
    seguro.lanzar(*tiro)
    while not seguro.impactos:
        seguro.actualizar(seguro.h)
    assert x_max > 17                                           # atravesó la aguja (x = 15)
    assert 14 < seguro.impactos[0].x < 16                       # chocó contra ella


def test_entra_al_hoyo():
    n = cargar_niveles("data/niveles.json")[0]
    xs, ys = zip(*n["puntos"])
    m = Motor(Terreno(xs, ys)); m.hoyo_x = n["hoyo"]; m.colocar(n["inicio"])
    assert m.simular_tiro(16, 6) == "hoyo"


def test_casos_borde():
    m = motor_plano()
    with pytest.raises(ValueError):
        m.h = 0
    with pytest.raises(ValueError):
        m.h = -0.01
    with pytest.raises(ValueError):
        m.metodo = "verlet_magico"
    with pytest.raises(ValueError):
        m.colocar(-3)
    with pytest.raises(ValueError):
        m.lanzar(0, -5)                                         # hacia el suelo
    m.lanzar(1, 5)
    with pytest.raises(ValueError):
        m.lanzar(1, 5)                                          # en pleno vuelo


def test_niveles_corruptos(tmp_path):
    malo = tmp_path / "malo.json"
    malo.write_text("{ esto no es json", encoding="utf-8")
    with pytest.raises(ValueError):
        cargar_niveles(str(malo))
    incompleto = tmp_path / "inc.json"
    incompleto.write_text('{"niveles": [{"nombre": "x"}]}', encoding="utf-8")
    with pytest.raises(ValueError):
        cargar_niveles(str(incompleto))
    with pytest.raises(ValueError):
        cargar_niveles(str(tmp_path / "no_existe.json"))


def test_terreno_rechaza_puntos_cruzados():
    T = Terreno([0, 8, 16, 24, 32], [2, 3, 4, 3, 2])
    with pytest.raises(ValueError):
        T.mover_punto(2, 30.0, 4.0)                             # pasaría a su vecino
