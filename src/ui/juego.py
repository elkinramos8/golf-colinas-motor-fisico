"""Interfaz gráfica del juego (Pygame).

La UI solo dibuja y traduce el mouse/teclado a llamadas del motor; toda la
matemática vive en src/numerics y src/fisica (separación lógica / interfaz).
"""
from __future__ import annotations

import csv
import datetime as _dt
import math
import os

import numpy as np
import pygame

from src.fisica.motor import Motor, Parametros
from src.fisica.terreno import Terreno, cargar_niveles
from src.numerics import integracion, raices

ANCHO, ALTO = 1280, 720
ESCALA = 40.0                       # píxeles por metro (mundo 32 m × 18 m)
MUNDO_W, MUNDO_H = ANCHO / ESCALA, ALTO / ESCALA

# Paleta
CIELO_1, CIELO_2 = (24, 32, 64), (86, 120, 170)
PASTO, PASTO_BORDE, TIERRA = (76, 150, 72), (150, 210, 110), (58, 44, 36)
BLANCO, NEGRO = (245, 245, 245), (15, 15, 20)
AMARILLO, ROJO, MORADO = (250, 205, 90), (220, 70, 60), (180, 120, 255)
PANEL = (16, 20, 36)

INTEGRADORES = list(integracion.METODOS)          # euler, euler_semi, rk4
METODOS_RAIZ = list(raices.METODOS)              # biseccion, regula_falsi, secante, newton


NIVEL_RESPALDO = {"nombre": "Nivel de respaldo", "inicio": 2.0, "hoyo": 27.0, "par": 2,
                  "puntos": [[0, 3], [8, 4], [16, 6], [24, 3.5], [26, 3.5], [28, 3.5], [32, 4]]}


def a_pantalla(x, y):
    return int(round(x * ESCALA)), int(round(ALTO - y * ESCALA))


def a_mundo(px, py):
    return px / ESCALA, (ALTO - py) / ESCALA


class Juego:
    def __init__(self, superficie=None, ruta_niveles=None):
        pygame.init()
        self.pantalla = superficie or pygame.display.set_mode((ANCHO, ALTO))
        pygame.display.set_caption("Golf de Colinas · Motor físico 2D (Métodos Numéricos)")
        self.f_chica = pygame.font.SysFont("arial", 15)
        self.f_media = pygame.font.SysFont("arial", 18, bold=True)
        self.f_grande = pygame.font.SysFont("arial", 44, bold=True)
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.base = base
        self.ruta_niveles = ruta_niveles or os.path.join(base, "data", "niveles.json")
        error_carga = None
        try:
            self.niveles = cargar_niveles(self.ruta_niveles)
        except ValueError as e:                 # archivo corrupto: se juega el nivel de respaldo
            self.niveles, error_carga = [NIVEL_RESPALDO], str(e)
        self.metodo, self.metodo_raiz = "rk4", "biseccion"
        self.i_h = Motor.PASOS_H.index(1 / 240)
        self.con_fantasma = False
        self.editando = False
        self.ayuda = False
        self.mensaje, self.t_mensaje = "", 0.0
        self.cargar_nivel(0)
        if error_carga:
            self.avisar("No se pudo leer el archivo de niveles: " + error_carga, 8)

    # ------------------------------------------------------------ niveles
    def cargar_nivel(self, i):
        self.i_nivel = i % len(self.niveles)
        n = self.niveles[self.i_nivel]
        xs, ys = zip(*n["puntos"])
        self.terreno = Terreno(xs, ys, ancho=MUNDO_W, alto=MUNDO_H)
        self.motor = self._nuevo_motor(ccd=True)
        self.inicio = float(n["inicio"])
        self.motor.colocar(self.inicio)
        self.golpes, self.par = 0, n.get("par", 3)
        self.fantasma = None
        self.estela, self.estela_f = [], []
        self.apuntando, self.mouse = False, (0, 0)
        self.punto_sel = None

    def _nuevo_motor(self, ccd):
        m = Motor(self.terreno, Parametros(), metodo=self.metodo,
                  metodo_raiz=self.metodo_raiz, h=Motor.PASOS_H[self.i_h], ccd=ccd)
        m.hoyo_x = float(self.niveles[self.i_nivel]["hoyo"])
        return m

    def avisar(self, texto, dur=2.5):
        self.mensaje, self.t_mensaje = texto, dur

    # ------------------------------------------------------------ entrada
    def evento(self, ev):
        if ev.type == pygame.KEYDOWN:
            self._tecla(ev.key)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            self._click(ev.pos)
        elif ev.type == pygame.MOUSEMOTION:
            self.mouse = ev.pos
            if self.editando and self.punto_sel is not None:
                self._mover_punto(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            if self.apuntando:
                self._soltar(ev.pos)
            self.punto_sel = None

    def _tecla(self, k):
        if k == pygame.K_i:
            self.metodo = INTEGRADORES[(INTEGRADORES.index(self.metodo) + 1) % len(INTEGRADORES)]
            self.motor.metodo = self.metodo
            self.avisar(f"Integrador: {integracion.NOMBRES[self.metodo]}")
        elif k == pygame.K_m:
            self.metodo_raiz = METODOS_RAIZ[(METODOS_RAIZ.index(self.metodo_raiz) + 1) % len(METODOS_RAIZ)]
            self.motor.metodo_raiz = self.metodo_raiz
            self.avisar(f"Raíces: {raices.NOMBRES[self.metodo_raiz]}")
        elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self._cambiar_h(+1)
        elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self._cambiar_h(-1)
        elif k == pygame.K_f:
            self.con_fantasma = not self.con_fantasma
            self.avisar("Pelota fantasma (sin raíces): " + ("ON" if self.con_fantasma else "OFF"))
        elif k == pygame.K_e:
            self.editando = not self.editando
            self.avisar("Editar terreno: arrastra los puntos amarillos" if self.editando else "Edición terminada")
        elif k == pygame.K_r:
            self.cargar_nivel(self.i_nivel)
        elif k in (pygame.K_n, pygame.K_RETURN):
            self.cargar_nivel(self.i_nivel + 1)
        elif k == pygame.K_s:
            self.exportar()
        elif k == pygame.K_h:
            self.ayuda = not self.ayuda

    def _cambiar_h(self, d):
        self.i_h = min(max(self.i_h + d, 0), len(Motor.PASOS_H) - 1)
        h = Motor.PASOS_H[self.i_h]
        self.motor.h = h
        if self.fantasma:
            self.fantasma.h = h
        self.avisar(f"Paso h = 1/{round(1 / h)} s")

    def _click(self, pos):
        x, y = a_mundo(*pos)
        if self.editando:
            d = [math.hypot(x - px, y - py) for px, py in zip(self.terreno.xs, self.terreno.ys)]
            i = int(np.argmin(d))
            self.punto_sel = i if d[i] < 0.8 else None
            return
        bx, by = self.motor.estado[:2]
        if self.motor.modo in ("reposo",) and math.hypot(x - bx, y - by) < 1.5:
            self.apuntando = True

    def _velocidad_tiro(self, pos):
        x, y = a_mundo(*pos)
        bx, by = self.motor.estado[:2]
        vx, vy = (bx - x) * 4.0, (by - y) * 4.0          # resortera: 4 (m/s) por metro
        rap = math.hypot(vx, vy)
        vmax = self.motor.p.v_max_tiro
        if rap > vmax:
            vx, vy = vx * vmax / rap, vy * vmax / rap
        return vx, vy

    def _soltar(self, pos):
        self.apuntando = False
        vx, vy = self._velocidad_tiro(pos)
        if math.hypot(vx, vy) < 0.5:
            return
        self.tirar(vx, vy)

    def tirar(self, vx, vy):
        try:
            x0 = self.motor.estado[0]
            self.motor.lanzar(vx, vy)
        except ValueError as e:
            self.avisar(str(e))
            return
        self.golpes += 1
        self.estela = [tuple(self.motor.estado[:2])]
        if self.con_fantasma:
            self.fantasma = self._nuevo_motor(ccd=False)
            self.fantasma.colocar(x0)
            self.fantasma.hoyo_x = None
            self.fantasma.lanzar(vx, vy)
            self.estela_f = [tuple(self.fantasma.estado[:2])]
        else:
            self.fantasma = None

    def _mover_punto(self, pos):
        x, y = a_mundo(*pos)
        try:
            self.terreno.mover_punto(self.punto_sel, x, y)
            if self.motor.modo == "reposo":
                self.motor.colocar(self.motor.estado[0])
        except ValueError as e:
            self.avisar(str(e), 1.2)

    # ------------------------------------------------------------ lógica
    def actualizar(self, dt):
        """Paso fijo: el tiempo real se acumula y la física avanza en pasos
        exactos de tamaño h (si h > 1/60 s, la pelota avanza a saltos, que es
        justo lo que muestra el problema del tunneling)."""
        dt = min(dt, 1 / 20)                     # evita saltos si la ventana se congela
        self.t_mensaje = max(0.0, self.t_mensaje - dt)
        self.acumulado = getattr(self, "acumulado", 0.0) + dt
        h = self.motor.h
        while self.acumulado >= h - 1e-12:
            self.acumulado -= h
            if self.motor.modo in ("vuelo", "rodando"):
                self.motor.actualizar(h)
                self.estela.append(tuple(self.motor.estado[:2]))
                if self.motor.modo == "hoyo":
                    self.avisar(f"¡Hoyo en {self.golpes} golpe(s)!  (Enter: siguiente nivel)", 6)
            if self.fantasma is not None and self.fantasma.modo in ("vuelo", "rodando"):
                self.fantasma.actualizar(h)
                self.estela_f.append(tuple(self.fantasma.estado[:2]))

    def prediccion(self, vx, vy, segundos=1.2):
        """Trayectoria prevista del tiro (hasta el primer contacto)."""
        m = self._nuevo_motor(ccd=True)
        m.hoyo_x = None
        m.colocar(self.motor.estado[0])
        try:
            m.lanzar(vx, vy)
        except ValueError:
            return []
        pts = []
        while m.t < segundos and m.modo == "vuelo" and not m.impactos:
            m.actualizar(0.04)
            pts.append(tuple(m.estado[:2]))
        return pts

    # ------------------------------------------------------------ exportar
    def exportar(self):
        carpeta = os.path.join(self.base, "exports")
        os.makedirs(carpeta, exist_ok=True)
        sello = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        r = self.motor.registro
        ruta_csv = os.path.join(carpeta, f"tiro_{sello}.csv")
        with open(ruta_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "x", "y", "vx", "vy", "energia_por_masa", "modo"])
            for fila in zip(r.t, r.x, r.y, r.vx, r.vy, r.energia, r.modo):
                w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in fila])
        ruta_imp = os.path.join(carpeta, f"impactos_{sello}.csv")
        with open(ruta_imp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "x", "y", "tau", "iteraciones", "residuo", "metodo", "v_normal"])
            for im in self.motor.impactos:
                w.writerow([im.t, im.x, im.y, im.tau, im.iteraciones, im.residuo, im.metodo, im.v_normal])
        pygame.image.save(self.pantalla, os.path.join(carpeta, f"captura_{sello}.png"))
        self.avisar(f"Exportado en exports/ (tiro_{sello}.csv y captura)")

    # ------------------------------------------------------------ dibujo
    def dibujar(self):
        p = self.pantalla
        for yy in range(0, ALTO, 4):                       # cielo degradado
            a = yy / ALTO
            col = [int(CIELO_1[c] * (1 - a) + CIELO_2[c] * a) for c in range(3)]
            pygame.draw.rect(p, col, (0, yy, ANCHO, 4))
        xs, ys = self.terreno.muestras(320)
        suelo = [a_pantalla(x, y) for x, y in zip(xs, ys)]
        pygame.draw.polygon(p, TIERRA, suelo + [(ANCHO, ALTO), (0, ALTO)])
        pygame.draw.lines(p, PASTO, False, suelo, 10)
        pygame.draw.lines(p, PASTO_BORDE, False, suelo, 3)
        self._dibujar_hoyo()
        if self.editando:
            for px, py in zip(self.terreno.xs, self.terreno.ys):
                pygame.draw.circle(p, AMARILLO, a_pantalla(px, py), 7)
                pygame.draw.circle(p, NEGRO, a_pantalla(px, py), 7, 2)
        if len(self.estela_f) > 1:
            pygame.draw.lines(p, MORADO, False, [a_pantalla(*q) for q in self.estela_f], 2)
        if len(self.estela) > 1:
            pygame.draw.lines(p, AMARILLO, False, [a_pantalla(*q) for q in self.estela], 2)
        for im in self.motor.impactos:
            pygame.draw.circle(p, ROJO, a_pantalla(im.x, im.y), 4)
        r_px = int(self.motor.p.radio * ESCALA)
        if self.fantasma is not None:
            s = pygame.Surface((2 * r_px, 2 * r_px), pygame.SRCALPHA)
            pygame.draw.circle(s, (*MORADO, 150), (r_px, r_px), r_px)
            fx, fy = a_pantalla(*self.fantasma.estado[:2])
            p.blit(s, (fx - r_px, fy - r_px))
        if self.motor.modo != "hoyo":
            pygame.draw.circle(p, BLANCO, a_pantalla(*self.motor.estado[:2]), r_px)
            pygame.draw.circle(p, NEGRO, a_pantalla(*self.motor.estado[:2]), r_px, 1)
        if self.apuntando:
            self._dibujar_apuntado()
        self._dibujar_hud()

    def _dibujar_hoyo(self):
        p = self.pantalla
        hx = self.motor.hoyo_x
        hy = self.terreno.altura(hx)
        x0, y0 = a_pantalla(hx, hy)
        w = int(self.motor.p.ancho_hoyo * ESCALA)
        pygame.draw.rect(p, NEGRO, (x0 - w // 2, y0 - 2, w, 12))
        pygame.draw.line(p, BLANCO, (x0, y0), (x0, y0 - 90), 3)
        pygame.draw.polygon(p, ROJO, [(x0, y0 - 90), (x0 + 42, y0 - 78), (x0, y0 - 66)])

    def _dibujar_apuntado(self):
        vx, vy = self._velocidad_tiro(self.mouse)
        b = a_pantalla(*self.motor.estado[:2])
        pygame.draw.line(self.pantalla, BLANCO, b, self.mouse, 2)
        for q in self.prediccion(vx, vy)[::2]:
            pygame.draw.circle(self.pantalla, BLANCO, a_pantalla(*q), 3)
        t = self.f_media.render(f"{math.hypot(vx, vy):.1f} m/s · {math.degrees(math.atan2(vy, vx)):.0f}°", True, BLANCO)
        self.pantalla.blit(t, (b[0] + 18, b[1] - 40))

    def _texto(self, txt, pos, f=None, col=BLANCO):
        self.pantalla.blit((f or self.f_chica).render(txt, True, col), pos)

    def _dibujar_hud(self):
        p = self.pantalla
        n = self.niveles[self.i_nivel]
        caja = pygame.Surface((330, 64), pygame.SRCALPHA); caja.fill((*PANEL, 200))
        p.blit(caja, (12, 12))
        self._texto(n["nombre"], (24, 18), self.f_media, AMARILLO)
        self._texto(f"Golpes: {self.golpes}    Par: {self.par}", (24, 46), self.f_media)

        m = self.motor
        filas = [
            ("MOTOR FÍSICO", AMARILLO, self.f_media),
            (f"Integrador [I]: {integracion.NOMBRES[m.metodo]}", BLANCO, None),
            (f"Raíces [M]: {raices.NOMBRES[m.metodo_raiz]}", BLANCO, None),
            (f"Paso h [+/-]: 1/{round(1 / m.h)} s", BLANCO, None),
            (f"Estado: {m.modo}   t = {m.t:5.2f} s", BLANCO, None),
            (f"Energía/m: {m.energia():7.2f} J/kg", BLANCO, None),
        ]
        if m.impactos:
            im = m.impactos[-1]
            filas += [("Último choque (raíz):", AMARILLO, None),
                      (f"  τ = {im.tau * 1000:.4f} ms, {im.iteraciones} iteraciones", BLANCO, None),
                      (f"  |holgura| = {im.residuo:.1e} m,  v_n = {im.v_normal:.2f}", BLANCO, None)]
        if self.fantasma is not None:
            filas.append((f"Fantasma sin raíces: atravesó {self.fantasma.atravesos}×", MORADO, None))
        alto = 16 + sum(22 if f else 20 for _, _, f in filas)
        caja = pygame.Surface((330, alto), pygame.SRCALPHA); caja.fill((*PANEL, 210))
        p.blit(caja, (ANCHO - 342, 12))
        x0, y = ANCHO - 330, 20
        for txt, col, f in filas:
            self._texto(txt, (x0, y), f, col)
            y += 22 if f else 20
        pie = "Arrastra desde la pelota y suelta · E editar terreno · F fantasma · S exportar · N nivel · R reiniciar · H ayuda"
        self._texto(pie, (12, ALTO - 24), None, (230, 230, 230))
        if self.t_mensaje > 0:
            t = self.f_media.render(self.mensaje, True, AMARILLO)
            p.blit(t, (ANCHO // 2 - t.get_width() // 2, 90))
        if self.motor.modo == "hoyo":
            t = self.f_grande.render("¡HOYO!", True, AMARILLO)
            p.blit(t, (ANCHO // 2 - t.get_width() // 2, 130))
        if self.ayuda:
            self._dibujar_ayuda()

    def _dibujar_ayuda(self):
        caja = pygame.Surface((640, 330), pygame.SRCALPHA); caja.fill((*PANEL, 235))
        x, y = ANCHO // 2 - 320, ALTO // 2 - 165
        self.pantalla.blit(caja, (x, y))
        lineas = [
            ("Cómo funciona el motor", AMARILLO),
            ("1. SPLINES: el terreno es un spline cúbico natural (sistema tridiagonal).", BLANCO),
            ("   Su derivada da la normal para el rebote; su curvatura, si la pelota despega.", BLANCO),
            ("2. INTEGRACIÓN: la pelota vuela con gravedad + aire (RK4, Euler, semi-implícito).", BLANCO),
            ("3. RAÍCES: el instante exacto del choque es la raíz de holgura(τ) = 0.", BLANCO),
            ("", BLANCO),
            ("Controles", AMARILLO),
            ("Mouse: arrastra desde la pelota hacia atrás y suelta (resortera)", BLANCO),
            ("I integrador · M método de raíces · +/- paso h · F pelota fantasma", BLANCO),
            ("E editar terreno · S exportar CSV/PNG · N siguiente nivel · R reiniciar", BLANCO),
            ("La pelota fantasma (morada) NO usa raíces: con h grande atraviesa las crestas.", MORADO),
        ]
        for txt, col in lineas:
            self._texto(txt, (x + 20, y + 16), self.f_media if col == AMARILLO else None, col)
            y += 27


def ejecutar(ruta_niveles=None):
    juego = Juego(ruta_niveles=ruta_niveles)
    reloj = pygame.time.Clock()
    while True:
        dt = reloj.tick(60) / 1000
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            juego.evento(ev)
        juego.actualizar(dt)
        juego.dibujar()
        pygame.display.flip()
