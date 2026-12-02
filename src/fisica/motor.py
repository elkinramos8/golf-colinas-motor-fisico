"""Motor físico 2D: une los tres métodos numéricos en un pipeline.

    Splines (terreno)  ──►  Integración (movimiento)  ──►  Raíces (instante del choque)
         S, S', S''            RK4 / Euler / semi           bisección / secante / ...
                                       ▲                            │
                                       └──── rebote con la normal ◄─┘

Estados de la pelota:
  vuelo   -> integra x'' = -k|v|v,  y'' = -g - k|v|v_y  (gravedad + aire cuadrático)
  rodando -> se mueve pegada al spline: u' = -g sinθ - c_r g cosθ sign(u) - k u|u|
  reposo  -> quieta (fricción estática)
  hoyo    -> entró al hoyo
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from src.numerics import integracion, raices


@dataclass
class Parametros:
    g: float = 9.81            # gravedad (m/s²)
    radio: float = 0.25        # radio de la pelota (m)
    k_aire: float = 0.015      # arrastre cuadrático por unidad de masa (1/m)
    restitucion: float = 0.55  # fracción de la velocidad normal que se conserva al rebotar
    friccion: float = 0.15     # fracción de la velocidad tangencial que se pierde al rebotar
    rodadura: float = 0.10     # coeficiente de resistencia a la rodadura
    mu_estatico: float = 0.25  # pendiente máxima (tanθ) en la que la pelota puede quedarse quieta
    v_rodar: float = 1.2       # si tras el rebote |v_n| < v_rodar, pasa a rodar
    v_reposo: float = 0.08     # velocidad bajo la cual se detiene
    v_captura: float = 4.0     # velocidad máxima para caer en el hoyo
    ancho_hoyo: float = 0.7    # ancho del hoyo (m)
    v_max_tiro: float = 26.0   # rapidez máxima de un tiro


@dataclass
class Impacto:
    t: float
    x: float
    y: float
    tau: float                 # instante del choque dentro del paso
    iteraciones: int
    residuo: float
    metodo: str
    v_normal: float


@dataclass
class Registro:
    """Historia de un tiro, para graficar y exportar a CSV."""
    t: list = field(default_factory=list)
    x: list = field(default_factory=list)
    y: list = field(default_factory=list)
    vx: list = field(default_factory=list)
    vy: list = field(default_factory=list)
    energia: list = field(default_factory=list)
    modo: list = field(default_factory=list)

    def agregar(self, t, s, e, modo):
        self.t.append(t); self.x.append(s[0]); self.y.append(s[1])
        self.vx.append(s[2]); self.vy.append(s[3]); self.energia.append(e); self.modo.append(modo)


class Motor:
    """Simula una pelota sobre un terreno spline.

    metodo       : 'euler' | 'euler_semi' | 'rk4'          (integración)
    metodo_raiz  : 'biseccion' | 'regula_falsi' | 'secante' | 'newton'
    h            : paso de tiempo de la física (s)
    ccd          : True = detección continua con raíces; False = solo se revisa
                   el final del paso (el método ingenuo, que sufre tunneling)
    """

    PASOS_H = (1 / 960, 1 / 480, 1 / 240, 1 / 120, 1 / 60, 1 / 30, 1 / 15)

    def __init__(self, terreno, params=None, metodo="rk4", metodo_raiz="biseccion",
                 h=1 / 240, ccd=True, tol_raiz=1e-9):
        self.terreno = terreno
        self.p = params or Parametros()
        self.metodo = metodo
        self.metodo_raiz = metodo_raiz
        self.h = h
        self.ccd = ccd
        self.tol_raiz = tol_raiz
        self.hoyo_x = None
        self.estado = np.zeros(4)
        self.u = 0.0                 # rapidez a lo largo del suelo (modo rodando)
        self.modo = "reposo"
        self.t = 0.0
        self.impactos: list[Impacto] = []
        self.registro = Registro()
        self.atravesos = 0           # veces que la pelota quedó bajo el suelo (solo sin CCD)

    # ------------------------------------------------------------------ props
    @property
    def h(self):
        return self._h

    @h.setter
    def h(self, valor):
        if not (isinstance(valor, (int, float)) and valor > 0 and math.isfinite(valor)):
            raise ValueError("El paso h debe ser un número positivo")
        if valor > 0.1:
            raise ValueError("El paso h es demasiado grande (máximo 0.1 s)")
        self._h = float(valor)

    @property
    def metodo(self):
        return self._metodo

    @metodo.setter
    def metodo(self, valor):
        if valor not in integracion.METODOS:
            raise ValueError(f"Integrador desconocido: {valor}")
        self._metodo = valor
        self._paso = integracion.METODOS[valor]

    # ------------------------------------------------------------- utilidades
    def colocar(self, x, sobre_suelo=True, y=None):
        """Pone la pelota quieta en x, apoyada sobre el terreno."""
        if not (self.p.radio <= x <= self.terreno.ancho - self.p.radio):
            raise ValueError("La posición está fuera del mundo")
        if sobre_suelo:
            y = self._y_apoyo(x)
        self.estado = np.array([x, y, 0.0, 0.0])
        self.u = 0.0
        self.modo = "reposo" if sobre_suelo else "vuelo"
        self.t = 0.0
        self.impactos.clear()
        self.registro = Registro()
        self.atravesos = 0

    def _y_apoyo(self, x):
        """Altura del centro de la pelota apoyada en x (curva paralela al suelo)."""
        m = self.terreno.pendiente(x)
        return self.terreno.altura(x) + self.p.radio * math.hypot(1.0, m)

    def energia(self, s=None):
        """Energía mecánica por unidad de masa: v²/2 + g y."""
        s = self.estado if s is None else s
        return 0.5 * (s[2] ** 2 + s[3] ** 2) + self.p.g * s[1]

    def holgura(self, s):
        """Distancia aproximada (con signo) entre la pelota y el suelo, medida
        en la dirección normal: (y − S(x))·cosθ − r. Negativa = penetración."""
        x, y = s[0], s[1]
        m = self.terreno.pendiente(x)
        return (y - self.terreno.altura(x)) / math.hypot(1.0, m) - self.p.radio

    def _d_holgura(self, s):
        """Derivada aproximada de la holgura respecto del tiempo (para Newton)."""
        m = self.terreno.pendiente(s[0])
        return (s[3] - m * s[2]) / math.hypot(1.0, m)

    # ---------------------------------------------------------- dinámica vuelo
    def f_vuelo(self, t, s):
        """Lado derecho de la EDO en vuelo: s = [x, y, vx, vy]."""
        vx, vy = s[2], s[3]
        rap = math.hypot(vx, vy)
        k = self.p.k_aire
        return np.array([vx, vy, -k * rap * vx, -self.p.g - k * rap * vy])

    def _avanzar(self, s, tau):
        """Estado tras un paso de tamaño tau del integrador elegido."""
        return self._paso(self.f_vuelo, 0.0, s, tau)

    # ---------------------------------------------------------- API pública
    def lanzar(self, vx, vy):
        """Golpe: solo se puede lanzar si la pelota está quieta o rodando."""
        if self.modo not in ("reposo", "rodando"):
            raise ValueError("Solo se puede golpear la pelota cuando está quieta")
        rap = math.hypot(vx, vy)
        if not math.isfinite(rap):
            raise ValueError("Velocidad inválida")
        if rap > self.p.v_max_tiro:
            vx, vy = vx * self.p.v_max_tiro / rap, vy * self.p.v_max_tiro / rap
        x = self.estado[0]
        n = self.terreno.normal(x)
        if vx * n[0] + vy * n[1] <= 0:                 # no se puede golpear hacia el suelo
            raise ValueError("El tiro debe salir hacia arriba del terreno")
        self.estado = np.array([x, self._y_apoyo(x) + 1e-4, vx, vy])
        self.modo = "vuelo"
        self.impactos.clear()
        self.registro = Registro()
        self.t = 0.0
        self.registro.agregar(self.t, self.estado, self.energia(), self.modo)

    def actualizar(self, dt_total):
        """Avanza la simulación dt_total segundos en pasos de tamaño h."""
        restante = dt_total
        while restante > 1e-12 and self.modo in ("vuelo", "rodando"):
            dt = min(self.h, restante)
            if self.modo == "vuelo":
                self._paso_vuelo(dt)
            else:
                self._paso_rodando(dt)
            restante -= dt
            self.t += dt
            self.registro.agregar(self.t, self.estado, self.energia(), self.modo)

    def simular_tiro(self, vx, vy, t_max=30.0):
        """Lanza y simula hasta que la pelota se detiene (o t_max)."""
        self.lanzar(vx, vy)
        while self.modo in ("vuelo", "rodando") and self.t < t_max:
            self.actualizar(self.h)
        return self.modo

    # -------------------------------------------------------- paso en vuelo
    def _paso_vuelo(self, dt):
        s0 = self.estado
        resto = dt
        for _ in range(8):                       # como máximo 8 choques por paso
            s1 = self._avanzar(s0, resto)
            if not self.ccd:
                s0 = self._choque_ingenuo(s1)
                break
            intervalo = self._buscar_cambio_signo(s0, resto, s1)
            if intervalo is None:
                s0 = s1
                break
            tau, info = self._instante_choque(s0, *intervalo)
            sc = self._avanzar(s0, tau)
            s0 = self._rebotar(sc, tau, info)
            resto -= tau
            if self.modo != "vuelo" or resto <= 1e-12:
                break
        if self.modo == "vuelo":
            self.estado = self._paredes(s0)

    def _buscar_cambio_signo(self, s0, dt, s1=None):
        """Detección continua: muestrea la holgura dentro del paso con un
        espaciado menor que medio radio de recorrido, para no saltarse una
        cresta delgada. Devuelve (a, b) con holgura(a) >= 0 > holgura(b)."""
        s1 = self._avanzar(s0, dt) if s1 is None else s1
        rap = max(math.hypot(s0[2], s0[3]), math.hypot(s1[2], s1[3]))
        m = int(min(64, max(1, math.ceil(rap * dt / (0.5 * self.p.radio)))))
        a, ga = 0.0, self.holgura(s0)
        for j in range(1, m + 1):
            b = dt * j / m
            gb = self.holgura(self._avanzar(s0, b))
            if ga >= 0 > gb:
                return a, b
            a, ga = b, gb
        return None

    def _instante_choque(self, s0, a, b):
        """Resuelve holgura(τ) = 0 en [a, b] con el método de raíces elegido."""
        phi = lambda tau: self.holgura(self._avanzar(s0, tau))
        tol = self.tol_raiz
        if self.metodo_raiz == "biseccion":
            r = raices.biseccion(phi, a, b, tol=tol)
        elif self.metodo_raiz == "regula_falsi":
            r = raices.regula_falsi(phi, a, b, tol=tol)
        elif self.metodo_raiz == "secante":
            r = raices.secante(phi, a, b, tol=tol)
            if not (a - 1e-12 <= r.raiz <= b + 1e-12) or not r.convergio:
                r = raices.biseccion(phi, a, b, tol=tol)       # respaldo seguro
        elif self.metodo_raiz == "newton":
            dphi = lambda tau: self._d_holgura(self._avanzar(s0, tau))
            r = raices.newton(phi, dphi, b, tol=tol)
            if not (a - 1e-12 <= r.raiz <= b + 1e-12) or not r.convergio:
                r = raices.biseccion(phi, a, b, tol=tol)
        else:
            raise ValueError(f"Método de raíces desconocido: {self.metodo_raiz}")
        tau = min(max(r.raiz, a), b)
        return tau, r

    def _choque_ingenuo(self, s1):
        """Sin raíces: solo revisa el final del paso. Si quedó bajo el suelo,
        la sube a la superficie y rebota. No ve crestas que cruzó en medio."""
        if self.holgura(s1) < 0:
            self.atravesos += 1
            s1 = s1.copy()
            s1[1] = self._y_apoyo(s1[0])
            return self._rebotar(s1, None, None)
        return s1

    def _rebotar(self, sc, tau, info):
        """Refleja la velocidad respecto de la normal del spline en el punto de choque."""
        x = sc[0]
        n = self.terreno.normal(x)
        tg = self.terreno.tangente(x)
        v = sc[2:4]
        vn, vt = float(v @ n), float(v @ tg)
        if info is not None:
            self.impactos.append(Impacto(self.t + tau, x, sc[1], tau, info.iteraciones,
                                         info.residuo, self.metodo_raiz, vn))
        if self._en_hoyo(x) and math.hypot(*v) < self.p.v_captura * 1.25:
            self.modo = "hoyo"
            return np.array([self.hoyo_x, self.terreno.altura(self.hoyo_x), 0.0, 0.0])
        if vn >= 0:                                   # ya se está separando
            return sc
        vn2 = -self.p.restitucion * vn
        vt2 = (1 - self.p.friccion) * vt
        if vn2 < self.p.v_rodar:                      # rebote muy bajo: empieza a rodar
            self.modo = "rodando"
            self.u = vt2
            return np.array([x, self._y_apoyo(x), vt2 * tg[0], vt2 * tg[1]])
        nv = vn2 * n + vt2 * tg
        s = np.array([sc[0], sc[1], nv[0], nv[1]])
        # pequeño empujón hacia afuera para que la holgura empiece >= 0
        if self.holgura(s) < 0:
            s[:2] = s[:2] + (1e-9 - self.holgura(s)) * n
        return s

    def _paredes(self, s):
        r, W = self.p.radio, self.terreno.ancho
        if s[0] < r and s[2] < 0:
            s = s.copy(); s[0] = r; s[2] = -self.p.restitucion * s[2]
        elif s[0] > W - r and s[2] > 0:
            s = s.copy(); s[0] = W - r; s[2] = -self.p.restitucion * s[2]
        return s

    # -------------------------------------------------------- paso rodando
    def f_rodando(self, t, q):
        """q = [x, u]: x avanza con u·cosθ; u cambia por la gravedad tangencial,
        la resistencia a la rodadura y el aire."""
        x, u = q
        m = self.terreno.pendiente(x)
        c = 1 / math.hypot(1.0, m)                    # cosθ
        s = m * c                                     # sinθ
        signo = math.copysign(1.0, u) if abs(u) > 1e-9 else 0.0
        du = -self.p.g * s - self.p.rodadura * self.p.g * c * signo - self.p.k_aire * u * abs(u)
        return np.array([u * c, du])

    def _paso_rodando(self, dt):
        x = self.estado[0]
        q = integracion.METODOS[self.metodo](self.f_rodando, 0.0, np.array([x, self.u]), dt)
        x, u = float(q[0]), float(q[1])
        r, W = self.p.radio, self.terreno.ancho
        if x < r or x > W - r:                        # rebota en la pared
            x = min(max(x, r), W - r)
            u = -self.p.restitucion * u
        if abs(u) < 1e-9 or math.copysign(1, u) != math.copysign(1, self.u or u):
            # la fricción de rodadura no puede invertir el movimiento por sí sola
            pend = self.terreno.pendiente(x)
            if abs(pend) <= self.p.mu_estatico:
                u = 0.0
        self.u = u
        m = self.terreno.pendiente(x)
        tg = self.terreno.tangente(x)
        self.estado = np.array([x, self._y_apoyo(x), u * tg[0], u * tg[1]])
        # ¿cayó en el hoyo?
        if self._en_hoyo(x) and abs(u) < self.p.v_captura:
            self.modo = "hoyo"
            self.estado = np.array([self.hoyo_x, self.terreno.altura(self.hoyo_x), 0.0, 0.0])
            return
        # ¿se despega en una cresta? fuerza normal  N/m = g cosθ + u² κ  < 0
        kappa = self.terreno.curvatura(x)
        cos_t = 1 / math.hypot(1.0, m)
        if self.p.g * cos_t + u * u * kappa < 0:
            self.modo = "vuelo"
            self.estado[1] += 1e-6
            return
        # ¿se detuvo?
        if abs(u) < self.p.v_reposo and abs(m) <= self.p.mu_estatico:
            self.u = 0.0
            self.estado[2:] = 0.0
            self.modo = "reposo"

    def _en_hoyo(self, x):
        return self.hoyo_x is not None and abs(x - self.hoyo_x) < self.p.ancho_hoyo / 2
