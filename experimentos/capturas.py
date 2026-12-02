"""Genera capturas reales del juego sin abrir ventana (SDL en modo 'dummy').

Ejecutar desde la raíz:  python experimentos/capturas.py
"""
import os
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import pygame  # noqa: E402

from src.ui.juego import ANCHO, ALTO, Juego, a_pantalla  # noqa: E402

SALIDA = os.path.join(RAIZ, "docs", "capturas")
os.makedirs(SALIDA, exist_ok=True)
pygame.init()
sup = pygame.display.set_mode((ANCHO, ALTO))


def guardar(j, nombre):
    j.dibujar()
    pygame.image.save(sup, os.path.join(SALIDA, nombre))


def correr(j, segundos):
    for _ in range(int(segundos * 60)):
        j.actualizar(1 / 60)


# 1. Apuntando (con la trayectoria prevista)
j = Juego(sup)
bx, by = a_pantalla(*j.motor.estado[:2])
j.apuntando, j.mouse = True, (bx - 95, by + 70)
guardar(j, "01_apuntar.png")

# 2. En vuelo, con estela y puntos de choque
j = Juego(sup)
j.tirar(13.0, 9.0)
correr(j, 3.3)
guardar(j, "02_vuelo_rebotes.png")

# 3. ¡Hoyo!
j = Juego(sup)
j.tirar(16.0, 6.0)
correr(j, 8)
guardar(j, "03_hoyo.png")

# 4. Pelota fantasma sin raíces atravesando la aguja (h = 1/15 s)
j = Juego(sup)
j.cargar_nivel(1)
j.i_h = len(j.motor.PASOS_H) - 1
j.motor.h = j.motor.PASOS_H[j.i_h]
j.motor.colocar(6.0)
j.con_fantasma = True
j.tirar(15.0, 12.0)
correr(j, 1.25)
guardar(j, "04_fantasma_tunneling.png")

# 5. Editor de terreno (puntos de control del spline)
j = Juego(sup)
j.cargar_nivel(2)
j.editando = True
j.punto_sel = 5
j._mover_punto(a_pantalla(15.0, 9.5))
guardar(j, "05_editar_terreno.png")

# 6. Ayuda
j = Juego(sup)
j.ayuda = True
guardar(j, "06_ayuda.png")
print("capturas en", SALIDA)
