"""Golf de Colinas: motor físico 2D con splines, integración numérica y raíces.

Ejecutar:  python main.py                  (niveles de data/niveles.json)
           python main.py mis_niveles.json (otro archivo de niveles)
"""
import sys

from src.ui.juego import ejecutar

if __name__ == "__main__":
    ejecutar(sys.argv[1] if len(sys.argv) > 1 else None)
