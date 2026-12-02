<div align="center">

# ⛳ Golf de Colinas

**Motor físico 2D para videojuego con Splines, Integración numérica y Raíces**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![pygame-ce](https://img.shields.io/badge/pygame--ce-2.5-2E8B57)
![NumPy](https://img.shields.io/badge/NumPy-solo%20arreglos-013243?logo=numpy&logoColor=white)
![Métodos](https://img.shields.io/badge/métodos%20numéricos-programados%20desde%20cero-8A2BE2)
![Pruebas](https://img.shields.io/badge/pruebas%20unitarias-39%20pasan-success)
![Versión](https://img.shields.io/badge/versión-v1.0-blue)

<img src="docs/capturas/02_vuelo_rebotes.png" width="820" alt="Golf de Colinas: la pelota rebota sobre un terreno definido por un spline">

</div>

| | |
|---|---|
| **Universidad** | Universidad Nacional de San Agustín de Arequipa |
| **Escuela** | Ingeniería de Sistemas · Facultad de Ingeniería de Producción y Servicios |
| **Curso** | Métodos Numéricos · Trabajo Final (Guía 11) |
| **Tema** | **Versión E: Motor Físico para Videojuego 2D (Integración + Raíces + Splines)** |
| **Integrantes** | Quispe Mamani, Jose Gabriel · Ramos Ochochoque, Elkin Eder Brais |
| **Entregables** | [Perfil del proyecto + Reporte QA (Word)](entregables/Perfil_y_Reporte_QA_Golf_de_Colinas.docx) · [Reporte QA (md)](docs/REPORTE_QA.md) · [Paper IEEE (PDF)](entregables/Paper_IEEE_Golf_de_Colinas.pdf) · [Diapositivas (PDF)](entregables/Diapositivas_Golf_de_Colinas.pdf) |
| **Probar rápido** | [10. Instalación y ejecución](#10-instalación-y-ejecución) · [11. Pruebas](#11-pruebas-unitarias) |

---

## Contenido
1. [Introducción](#1-introducción)
2. [Planteamiento del problema](#2-planteamiento-del-problema)
3. [Objetivos](#3-objetivos)
4. [El juego: Golf de Colinas](#4-el-juego-golf-de-colinas)
5. [La solución: un pipeline de tres métodos](#5-la-solución-un-pipeline-de-tres-métodos)
6. [Módulo 1 — Splines cúbicos (el terreno)](#6-módulo-1--splines-cúbicos-el-terreno)
7. [Módulo 2 — Integración numérica (el movimiento)](#7-módulo-2--integración-numérica-el-movimiento)
8. [Módulo 3 — Raíces (el instante del choque)](#8-módulo-3--raíces-el-instante-del-choque)
9. [Arquitectura y requerimientos](#9-arquitectura-y-requerimientos)
10. [Instalación y ejecución](#10-instalación-y-ejecución)
11. [Pruebas unitarias](#11-pruebas-unitarias)
12. [Experimentos y resultados](#12-experimentos-y-resultados)
13. [Limitaciones y trabajo futuro](#13-limitaciones-y-trabajo-futuro)
14. [Conclusiones](#14-conclusiones)
15. [Exposición (10 min)](#15-exposición-10-min)
16. [Estructura del repositorio](#16-estructura-del-repositorio)
17. [Integrantes](#17-integrantes)
18. [Referencias](#18-referencias)
19. [Declaración de uso de IA](#19-declaración-de-uso-de-inteligencia-artificial)

---

## 1. Introducción

Detrás de cualquier videojuego con gravedad, rebotes o choques hay un **motor físico**: la parte del programa
que, 60 veces por segundo, calcula dónde está cada objeto, con qué velocidad se mueve y si tocó algo. Juegos como
*Angry Birds* o *Hollow Knight* usan motores como Box2D; nosotros construimos uno pequeño **desde cero**, sin
librerías de física, para que se vea qué método numérico resuelve cada parte del problema.

El resultado es **Golf de Colinas**, un minigolf 2D visto de costado: la pelota se lanza como una resortera,
vuela con gravedad y resistencia del aire, rebota sobre colinas suaves y rueda hasta detenerse o caer en el hoyo.
Tres métodos del curso trabajan encadenados:

| Pregunta del motor | Método numérico | Dónde está |
|---|---|---|
| ¿Cómo es el suelo? | **Spline cúbico natural** (sistema tridiagonal) | [`src/numerics/splines.py`](src/numerics/splines.py) |
| ¿Cómo se mueve la pelota? | **Integración de EDO**: Euler, Euler semi-implícito, **RK4**; cuadratura de trapecio y Simpson | [`src/numerics/integracion.py`](src/numerics/integracion.py) |
| ¿Cuándo exactamente choca? | **Raíces**: bisección, regula falsi, secante, Newton | [`src/numerics/raices.py`](src/numerics/raices.py) |

## 2. Planteamiento del problema

Simular un objeto que se mueve sobre un terreno irregular parece simple, pero tiene tres dificultades reales:

1. **El terreno no tiene fórmula.** Un diseñador de niveles solo marca algunos puntos; el juego necesita una curva
   suave que pase por ellos, sin picos raros, y además su pendiente (para rebotar en la dirección correcta) y su
   curvatura (para saber si la pelota se despega en una cresta). Un polinomio único que pase por 12 puntos oscila
   (fenómeno de Runge) y "hunde" el suelo; por eso se usan **splines**.
2. **El movimiento no tiene solución exacta.** Con resistencia del aire cuadrática,
   `x'' = −k|v|vₓ`, `y'' = −g − k|v|v_y`, las ecuaciones están acopladas y no son lineales; no hay una fórmula
   cerrada para la trayectoria. Hay que **integrarlas numéricamente** paso a paso, y el error depende del método y
   del paso *h*.
3. **Los choques ocurren entre dos frames.** El motor solo mira el mundo cada *h* segundos. Si la pelota va rápido,
   en un paso puede pasar *a través* de una colina delgada sin que nadie lo note (**tunneling**). Para evitarlo hay
   que encontrar el instante exacto τ\* en que la distancia al suelo se hace cero: un **problema de raíces**.

**Pregunta guía:** ¿cómo integrar splines, integración numérica y búsqueda de raíces en un motor físico que dé
trayectorias precisas, rebotes correctos y cero atravesamientos, y que corra en tiempo real (60 FPS)?

## 3. Objetivos

**Objetivo general.** Desarrollar un motor físico 2D para un videojuego que integre splines cúbicos, integración
numérica de EDO y métodos de búsqueda de raíces, programados desde cero, y validar su precisión y estabilidad.

**Objetivos específicos.**
1. Modelar el terreno con un **spline cúbico natural**, resolviendo el sistema tridiagonal con el algoritmo de
   Thomas, y usar sus derivadas para obtener la normal y la curvatura.
2. Programar y comparar **Euler, Euler semi-implícito y RK4** para el vuelo con gravedad y aire, midiendo su orden
   de convergencia y la deriva de energía; usar **trapecio/Simpson** para el balance de energía y la longitud de arco.
3. Implementar **bisección, regula falsi, secante y Newton** para hallar el instante exacto del choque (detección
   continua de colisiones) y comparar su velocidad de convergencia.
4. Integrar los tres módulos en un juego con **interfaz gráfica** (apuntar, editar terreno, elegir métodos y paso,
   exportar resultados) y validar el motor con pruebas unitarias y experimentos de error.

## 4. El juego: Golf de Colinas

<table>
<tr>
<td><img src="docs/capturas/01_apuntar.png" alt="Apuntando el tiro"></td>
<td><img src="docs/capturas/03_hoyo.png" alt="Hoyo en uno"></td>
</tr>
<tr>
<td align="center"><b>Apuntar:</b> arrastra desde la pelota y suelta. Los puntos blancos son la trayectoria prevista (RK4).</td>
<td align="center"><b>¡Hoyo!</b> La línea amarilla es la estela y los puntos rojos, los choques encontrados con raíces.</td>
</tr>
<tr>
<td><img src="docs/capturas/04_fantasma_tunneling.png" alt="Pelota fantasma atravesando la aguja"></td>
<td><img src="docs/capturas/05_editar_terreno.png" alt="Editor de terreno"></td>
</tr>
<tr>
<td align="center"><b>Tunneling:</b> con h = 1/15 s la pelota fantasma (morada, sin raíces) salta la aguja; la blanca (con raíces) choca y rebota.</td>
<td align="center"><b>Editor:</b> los puntos amarillos son los puntos de control del spline; al moverlos el terreno se recalcula.</td>
</tr>
</table>

**Cómo se juega**
1. La pelota empieza a la izquierda; el hoyo (bandera roja) está a la derecha, detrás de las colinas.
2. **Apuntar:** clic sobre la pelota, arrastra hacia atrás (como una resortera) y suelta. La distancia da la
   rapidez (4 m/s por metro, máx. 26 m/s) y la dirección, el ángulo.
3. La pelota **vuela** (gravedad + aire), **rebota** según la inclinación del suelo, **rueda** y se **detiene**.
4. Si entra al hoyo con poca velocidad, ganas. El objetivo es hacerlo en la menor cantidad de golpes (par).
5. Hay 3 niveles en [`data/niveles.json`](data/niveles.json): *Colina suave*, *La aguja* (una cresta delgada para
   mostrar el tunneling) y *Escalera*.

**Controles**

| Tecla / acción | Qué hace |
|---|---|
| Arrastrar desde la pelota | Apuntar y tirar |
| `I` | Cambia el integrador: Euler → Euler semi-implícito → RK4 |
| `M` | Cambia el método de raíces: bisección → regula falsi → secante → Newton |
| `+` / `-` | Cambia el paso h: 1/960 … 1/15 s |
| `F` | Activa la **pelota fantasma** sin raíces (para ver el tunneling) |
| `E` | Modo editor: arrastra los puntos de control del terreno |
| `S` | Exporta la trayectoria (CSV), los choques (CSV) y una captura (PNG) a `exports/` |
| `N` / `Enter` | Siguiente nivel · `R` reiniciar · `H` ayuda · `Esc` salir |

El panel de la derecha muestra en vivo el integrador, el método de raíces, el paso *h*, el estado de la pelota,
la energía por unidad de masa y los datos del último choque: el instante τ, las iteraciones y el residuo de la raíz.

## 5. La solución: un pipeline de tres métodos

Cada método alimenta al siguiente, igual que en el esquema que pide la guía:

```mermaid
flowchart LR
    A["Puntos de control<br/>(niveles.json o editor)"] --> B["MÓDULO 1 · SPLINE<br/>sistema tridiagonal (Thomas)<br/>S(x), S'(x), S''(x)"]
    B --> C["MÓDULO 2 · INTEGRACIÓN<br/>RK4 / Euler / semi-implícito<br/>avanza [x, y, vx, vy] un paso h"]
    C --> D{"¿la holgura cambia<br/>de signo en el paso?"}
    D -- no --> C
    D -- sí --> E["MÓDULO 3 · RAÍCES<br/>holgura(τ) = 0<br/>bisección / secante / Newton"]
    E --> F["Rebote con la normal del spline<br/>v' = −e·vₙ·n + (1−μ)·vₜ·t"]
    F --> C
    C --> G["UI (Pygame) + CSV/PNG<br/>+ trapecio/Simpson para energía"]
```

**Un paso del motor** ([`src/fisica/motor.py`](src/fisica/motor.py)):

1. Con el integrador elegido se calcula el estado al final del paso.
2. Se muestrea la **holgura** (distancia con signo de la pelota al suelo) dentro del paso, con un espaciado menor
   que medio radio de recorrido, para no saltarse una cresta delgada.
3. Si la holgura pasa de ≥ 0 a < 0 en un subintervalo [a, b], se resuelve `holgura(τ) = 0` con el método de
   raíces elegido. Cada evaluación de la función **re-integra** desde el inicio del paso un tiempo τ.
4. En el punto de choque se toma la **normal del spline**, se refleja la velocidad (restitución *e*, fricción μ) y
   se integra el tiempo que falta del paso.
5. Si el rebote es muy bajo, la pelota pasa a **rodar** pegada a la curva; si la fuerza normal se vuelve negativa
   en una cresta (`g cosθ + u²κ < 0`, con κ la curvatura del spline), se **despega** y vuelve a volar.

## 6. Módulo 1 — Splines cúbicos (el terreno)

📄 [`src/numerics/splines.py`](src/numerics/splines.py) · 🧪 [`tests/test_splines.py`](tests/test_splines.py)

**Qué es.** Entre cada par de puntos de control (xᵢ, yᵢ), (xᵢ₊₁, yᵢ₊₁) se usa un polinomio cúbico Sᵢ(x). En los
nodos interiores se exige que coincidan **S, S′ y S″**, así la curva no tiene esquinas. Las incógnitas son las
segundas derivadas Mᵢ = S″(xᵢ); con hᵢ = xᵢ₊₁ − xᵢ, la continuidad de S′ da, para i = 1, …, n−1:

```
h(i−1)·M(i−1) + 2·(h(i−1) + h(i))·M(i) + h(i)·M(i+1) = 6·[ (y(i+1) − y(i))/h(i) − (y(i) − y(i−1))/h(i−1) ]
```

con la condición **natural** M₀ = Mₙ = 0. Es un sistema **tridiagonal** de diagonal dominante, que se resuelve con
el **algoritmo de Thomas** en O(n): eliminación hacia adelante y sustitución hacia atrás (`resolver_tridiagonal`).
Luego, en el tramo i:

```
S(x) = Mᵢ(xᵢ₊₁−x)³/(6hᵢ) + Mᵢ₊₁(x−xᵢ)³/(6hᵢ) + (yᵢ/hᵢ − Mᵢhᵢ/6)(xᵢ₊₁−x) + (yᵢ₊₁/hᵢ − Mᵢ₊₁hᵢ/6)(x−xᵢ)
```

**Qué le da al motor.**

| Cantidad | Fórmula | Uso en el juego |
|---|---|---|
| Altura | S(x) | Dibujar el suelo, saber si la pelota lo tocó |
| Pendiente | S′(x) | Normal **n** = (−S′, 1)/√(1+S′²) y tangente para el rebote y la rodadura |
| Curvatura | κ = S″/(1+S′²)^{3/2} | Si `g cosθ + u²κ < 0`, la pelota se despega en la cresta |
| Longitud de arco | ∫ √(1+S′²) dx (Simpson) | Largo del recorrido del nivel |

**Por qué spline y no un polinomio.** Con los mismos 12 puntos del nivel 1, el polinomio de Lagrange de grado 11
baja hasta **y = −2.63 m** (debajo del suelo) cerca del borde; el spline se queda en [2.91, 8.02] m, que es el
rango real de los puntos.

<img src="docs/figuras/e1_terreno_spline.png" width="640" alt="Spline vs Lagrange, normales y curvatura">

**Validación:** el spline pasa exactamente por los nodos, S″ = 0 en los extremos, S, S′ y S″ son continuas, y
reproduce rectas sin error. Con f = sen x el error baja con **orden 4.00** en S y **3.00** en S′ (Tabla E2).

## 7. Módulo 2 — Integración numérica (el movimiento)

📄 [`src/numerics/integracion.py`](src/numerics/integracion.py) · 🧪 [`tests/test_integracion.py`](tests/test_integracion.py)

**El modelo.** Con estado **s** = [x, y, vₓ, v_y] y arrastre cuadrático (k por unidad de masa):

```
x' = vₓ        vₓ' = −k·|v|·vₓ
y' = v_y       v_y' = −g − k·|v|·v_y            con |v| = √(vₓ² + v_y²),  g = 9.81 m/s²,  k = 0.015 1/m
```

Al rodar, la pelota sigue la curva con rapidez tangencial *u*:
`u' = −g·senθ − c_r·g·cosθ·sign(u) − k·u|u|`, `x' = u·cosθ`, con tanθ = S′(x).

**Los tres integradores.**

| Método | Fórmula de un paso | Orden | Evaluaciones de f | Para qué |
|---|---|---|---|---|
| Euler explícito | sₙ₊₁ = sₙ + h·f(tₙ, sₙ) | 1 | 1 | Referencia simple |
| Euler semi-implícito | vₙ₊₁ = vₙ + h·a(sₙ); xₙ₊₁ = xₙ + h·vₙ₊₁ | 1 | 1 | El típico de los videojuegos; estable en oscilaciones |
| **RK4** | k₁ = f(t, s); k₂ = f(t+h/2, s+h/2·k₁); k₃ = f(t+h/2, s+h/2·k₂); k₄ = f(t+h, s+h·k₃); sₙ₊₁ = sₙ + h/6·(k₁+2k₂+2k₃+k₄) | **4** | 4 | El método por defecto del motor |

**Cuadratura.** `trapecio` y `simpson` compuestos (y `trapecio_muestras` para pasos no uniformes) se usan para:
- la **longitud de arco** del terreno: 34.602 m en el nivel 1;
- el **balance de energía** con aire: la energía perdida E(0) − E(t) debe ser igual a la disipada, ∫ k|v|³ dt.

**Elección de h.** Con RK4 y h = 1/240 s, el error de posición en un tiro de 2 s es ~4·10⁻¹² m y el costo de la
física es de 0.16 ms por frame (el presupuesto a 60 FPS es 16.7 ms). Por eso es el valor por defecto; el jugador
puede cambiarlo con `+`/`-` para ver cómo se degradan Euler y la detección ingenua.

## 8. Módulo 3 — Raíces (el instante del choque)

📄 [`src/numerics/raices.py`](src/numerics/raices.py) · 🧪 [`tests/test_raices.py`](tests/test_raices.py)

**La función.** Sea s(τ) el estado tras integrar un tiempo τ desde el inicio del paso. La **holgura** es la
distancia con signo de la pelota al suelo, medida en la dirección de la normal:

```
φ(τ) = [ y(τ) − S(x(τ)) ] · cosθ − r ,     cosθ = 1/√(1 + S′(x)²),     r = radio
```

Si φ(a) ≥ 0 y φ(b) < 0, hay un choque en [a, b]; el instante exacto es la **raíz** τ\* de φ.

| Método | Iteración | Convergencia | Necesita | Iteraciones en E5 (tol 10⁻¹⁴) |
|---|---|---|---|---|
| Bisección | m = (a+b)/2, conserva el subintervalo con cambio de signo | lineal (×½ por iteración) | cambio de signo | 42 |
| Regula falsi (Illinois) | c = (a·f(b) − b·f(a))/(f(b) − f(a)) | superlineal | cambio de signo | 5 |
| Secante | xₖ₊₁ = xₖ − f(xₖ)(xₖ − xₖ₋₁)/(f(xₖ) − f(xₖ₋₁)) | ≈ 1.618 | 2 puntos | 4 |
| Newton | xₖ₊₁ = xₖ − φ(xₖ)/φ′(xₖ), con φ′ ≈ (v_y − S′vₓ)·cosθ | cuadrática | derivada | 5 |

La **bisección** es el método por defecto porque **siempre** converge cuando hay cambio de signo, y en un juego
eso importa más que la velocidad. Secante y Newton son más rápidos, pero si su iteración sale del intervalo
[a, b], el motor vuelve automáticamente a la bisección (respaldo seguro).

**Detección continua (CCD).** Antes de buscar la raíz, el motor muestrea φ en `m = ⌈|v|·h / (r/2)⌉` puntos del paso
(máx. 64), para no saltarse una cresta más angosta que el paso. La alternativa ingenua, que solo revisa el final
del paso y "empuja" la pelota hacia arriba si quedó dentro del suelo, es la **pelota fantasma** del juego.

<img src="docs/figuras/e5_raices_convergencia.png" width="460" alt="Convergencia de los métodos de raíces">

## 9. Arquitectura y requerimientos

```mermaid
flowchart TB
    subgraph UI["src/ui · Interfaz (Pygame)"]
      J["juego.py<br/>Juego: eventos, dibujo, HUD, exportar"]
    end
    subgraph FIS["src/fisica · Modelo físico"]
      M["motor.py<br/>Motor, Parametros, Impacto, Registro"]
      T["terreno.py<br/>Terreno, cargar_niveles"]
    end
    subgraph NUM["src/numerics · Métodos puros (sin cajas negras)"]
      S["splines.py"]
      I["integracion.py"]
      R["raices.py"]
    end
    J --> M
    J --> T
    M --> I
    M --> R
    T --> S
    T --> I
```

La matemática no sabe nada de la interfaz: `src/numerics` solo usa NumPy como arreglo y se prueba sin abrir
ninguna ventana. La UI solo traduce el mouse y el teclado a llamadas del motor.

**Requerimientos funcionales**

| Código | Requerimiento | Dónde se cumple |
|---|---|---|
| RF-01 | Cargar niveles (puntos de control, inicio, hoyo) desde un archivo | `data/niveles.json` · `cargar_niveles` |
| RF-02 | Construir el terreno con un spline cúbico natural y editarlo con el mouse | `Terreno`, tecla `E` |
| RF-03 | Simular el vuelo con el integrador elegido (Euler, semi-implícito, RK4) y paso h configurable | `Motor`, teclas `I`, `+/-` |
| RF-04 | Detectar el instante exacto de cada choque con el método de raíces elegido | `Motor._instante_choque`, tecla `M` |
| RF-05 | Rebotar, rodar, despegar en crestas, detenerse y entrar al hoyo | `Motor._rebotar`, `_paso_rodando` |
| RF-06 | Mostrar trayectoria prevista, estela, choques, energía y datos de la raíz | HUD de `juego.py` |
| RF-07 | Exportar la trayectoria y los choques a CSV y la pantalla a PNG | tecla `S` → `exports/` |
| RF-08 | Comparar con una pelota sin raíces (tunneling) | tecla `F` |

**Requerimientos no funcionales**

| Código | Requerimiento | Evidencia |
|---|---|---|
| RNF-01 | Python 3.11+, métodos numéricos sin librerías de caja negra (NumPy solo para arreglos) | `src/numerics` |
| RNF-02 | Arquitectura modular: lógica matemática separada de la interfaz | diagrama de arriba |
| RNF-03 | Tiempo real: física < 16.7 ms por frame (60 FPS) | E7: 0.16 ms con RK4 y h = 1/240 |
| RNF-04 | Manejo de errores: h ≤ 0, puntos desordenados, archivos corruptos o tiros inválidos dan un mensaje, no un cierre | `tests/test_motor.py::test_casos_borde`, `test_niveles_corruptos` |
| RNF-05 | Reproducibilidad: experimentos con semilla fija que regeneran todas las figuras | `experimentos/experimentos.py` |

## 10. Instalación y ejecución

### 10.1 Requisitos
- Python 3.11 o superior
- `numpy`, `matplotlib`, `pygame-ce`, `pytest` (ver [`requirements.txt`](requirements.txt))

> Se usa **pygame-ce**, la edición comunitaria de Pygame, porque tiene paquetes para las versiones recientes de
> Python. Se importa igual: `import pygame`.

### 10.2 Instalar y jugar

```bash
git clone https://github.com/elkinramos8/golf-colinas-motor-fisico.git
cd golf-colinas-motor-fisico
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### 10.3 Regenerar resultados

```bash
python -m pytest -v                       # 39 pruebas unitarias
python experimentos/experimentos.py       # figuras en docs/figuras y tablas en data/resultados
python experimentos/capturas.py           # capturas del juego (sin abrir ventana)
```

### 10.4 Recorrido guiado (para la demo)
1. **Nivel 1:** apunta y tira. Mira en el panel el τ y las iteraciones de cada choque.
2. Presiona `M` varias veces y repite el tiro: las iteraciones bajan de ~22 (bisección) a ~4 (secante/Newton).
3. **Nivel 2 (`N`):** presiona `F` y sube h con `+` hasta 1/15 s. Tira fuerte hacia la aguja: la pelota morada la
   atraviesa; la blanca, no.
4. Presiona `I` para pasar a Euler con h = 1/15 y compara la trayectoria prevista con la de RK4.
5. **Nivel 3:** presiona `E` y arrastra un punto del terreno: el spline se recalcula y la pelota se apoya en la
   nueva curva.
6. Presiona `S` para exportar el tiro a CSV.

## 11. Pruebas unitarias

```bash
python -m pytest -v
# 39 passed
```

| Archivo | Pruebas | Qué verifica |
|---|---|---|
| `test_splines.py` | 9 | Thomas = eliminación densa (residuo A·x − b ≈ 0), estabilidad con una matriz mal condicionada (cond 6.5·10⁶), pivote nulo, interpolación en nodos, condición natural y continuidad de S, S′, S″, reproduce rectas, **orden 4**, entradas inválidas (x desordenadas, repetidas, NaN) |
| `test_integracion.py` | 6 | RK4 exacto en el tiro parabólico, **órdenes 1, 1 y 4** en el oscilador, Euler semi-implícito conserva mejor la energía, h ≤ 0, trapecio/Simpson exactos en rectas/cúbicas, longitud de arco |
| `test_raices.py` | 6 | Las 4 raíces de x² − 2, Newton ≤ secante < bisección en iteraciones, sin cambio de signo, derivada nula, tolerancia inválida |
| `test_motor.py` | 9 | Instante de choque = analítico (error < 10⁻⁷ s) con los 4 métodos, **nunca penetra** el suelo, altura del rebote = e², energía constante sin aire, **tunneling** sin raíces y no con raíces, hoyo, casos borde, JSON corrupto, puntos cruzados |

El detalle de las pruebas (unitarias, de integración, de usabilidad y el registro de bugs) está en el
[**Reporte QA**](docs/REPORTE_QA.md).

## 12. Experimentos y resultados

Todos los números salen de [`experimentos/experimentos.py`](experimentos/experimentos.py) y se guardan en
[`data/resultados/`](data/resultados/).

### E3. Orden de los integradores (tiro con aire, error de posición en t = 2 s)

| h (s) | Euler | Euler semi-implícito | RK4 |
|---|---|---|---|
| 1/15 | 5.19·10⁻¹ | 8.81·10⁻¹ | 2.94·10⁻⁷ |
| 1/30 | 2.59·10⁻¹ | 4.39·10⁻¹ | 1.81·10⁻⁸ |
| 1/60 | 1.29·10⁻¹ | 2.19·10⁻¹ | 1.12·10⁻⁹ |
| 1/120 | 6.45·10⁻² | 1.10·10⁻¹ | 6.94·10⁻¹¹ |
| 1/240 | 3.22·10⁻² | 5.47·10⁻² | 4.18·10⁻¹² |
| **orden observado** | **1.00** | **1.00** | **4.02** |

Sin aire, RK4 con h = 1/60 coincide con la parábola exacta (error 4·10⁻¹⁴ m): la solución es un polinomio de
grado 2 y RK4 la integra sin error de truncamiento.

<img src="docs/figuras/e3_convergencia_integradores.png" width="460" alt="Convergencia de Euler, semi-implícito y RK4">

### E4. Energía

<img src="docs/figuras/e4_energia.png" width="820" alt="Deriva de energía y balance con aire">

- **Sin aire** (izquierda), la energía debe ser constante. Con h = 1/30, Euler la **gana** y Euler semi-implícito
  la **pierde** a razón de g²h²/2 por paso; RK4 la conserva hasta el redondeo.
- **Con aire** (derecha), la energía perdida E(0) − E(t) coincide con la disipada ∫ k|v|³ dt calculada con el
  trapecio. El residuo máximo es 9.4·10⁻⁴ J/kg sobre 254.8 J/kg (0.0004 %).

### E5. Raíces: iteraciones para hallar el instante del choque

| Método | Iteraciones | Error en τ (s) |
|---|---|---|
| Bisección | 42 | 1.0·10⁻¹⁵ |
| Regula falsi | 5 | 2.7·10⁻¹⁵ |
| Secante | 4 | 2.7·10⁻¹⁵ |
| Newton | 5 | 2.8·10⁻¹⁵ |

### E6. Tunneling: 157 tiros al azar que, según una simulación de referencia, deben chocar con la aguja

| h (s) | 1/240 | 1/120 | 1/60 | 1/30 | 1/20 | 1/15 |
|---|---|---|---|---|---|---|
| Sin raíces: % que atraviesa | 0 | 0 | 1.9 | 8.3 | 22.9 | **36.9** |
| Con raíces: % que atraviesa | 0 | 0 | 0 | 0 | 0 | 0.6 |

<img src="docs/figuras/e6_tunneling.png" width="820" alt="Tunneling vs paso h">

El único caso que se escapa con raíces (h = 1/15) es un **roce tangencial con la punta**: la pelota toca la aguja
durante menos tiempo que el espaciado del muestreo. Está documentado como limitación en el Reporte QA.

### E7. Costo (tiempo real)

| Integrador | h | µs por paso | ms de física por frame (60 FPS) |
|---|---|---|---|
| Euler | 1/240 | 25.5 | 0.10 |
| Euler semi-implícito | 1/240 | 26.0 | 0.10 |
| RK4 | 1/240 | 39.7 | 0.16 |

RK4 hace 4 evaluaciones por paso, pero cuesta apenas 1.5 veces más que Euler (el resto del tiempo se va en la
detección de choques) y da un error unas 8 mil millones de veces menor.

## 13. Limitaciones y trabajo futuro

- **Roces tangenciales:** la detección por muestreo puede perder un contacto más corto que el espaciado de las
  muestras (0.6 % de los tiros con h = 1/15; 0 % con h ≤ 1/20). Mejora: muestrear con una cota de la curvatura o
  usar *conservative advancement*.
- **Holgura vertical-normal aproximada:** se mide sobre la tangente local, que es exacta en suelo recto y una buena
  aproximación cuando el radio de curvatura es mayor que el de la pelota.
- **Paso fijo:** un integrador adaptativo (RKF45) ajustaría h solo en los momentos difíciles.
- **Una sola pelota:** el siguiente paso sería varios cuerpos y choques entre ellos (detección amplia con grillas).
- **Spline natural:** fija S″ = 0 en los bordes; un spline "sujeto" permitiría fijar la pendiente en los extremos.

## 14. Conclusiones

1. **Los tres métodos se necesitan entre sí.** El spline da el suelo y su normal; la integración mueve la pelota;
   las raíces dicen cuándo usar esa normal. Si falta uno, el juego se rompe: sin spline no hay suelo suave ni
   normal, sin integración no hay movimiento con aire, y sin raíces la pelota atraviesa las colinas (37 % de los
   tiros con h = 1/15).
2. **El orden del método importa más que el costo.** RK4 cuesta 1.5 veces lo que Euler, pero su error es unas 8·10⁹
   veces menor con h = 1/240 (orden 4.02 frente a 1.00). La bisección necesita 42 iteraciones frente a 4 de la
   secante, pero nunca falla; por eso combinamos los dos con un respaldo.
3. **Validar contra lo conocido da confianza.** Parábola exacta, altura de rebote = e², conservación y balance de
   energía, órdenes teóricos y 39 pruebas automáticas confirman que el motor resuelve bien sus ecuaciones; los
   experimentos E6 y E7 muestran que además lo hace sin atravesar el suelo y en tiempo real.

## 15. Exposición (10 min)

| Tiempo | Bloque | Contenido |
|---|---|---|
| 0:00–2:00 | Gancho y problema | Video del tunneling: "¿por qué la pelota atravesó la montaña?" Los 3 problemas de un motor físico |
| 2:00–5:00 | Pipeline | Spline (sistema tridiagonal) → RK4 → raíces → rebote con la normal |
| 5:00–8:00 | Demo en vivo | Recorrido de la sección 10.4: cambiar integrador, raíces, h, fantasma, editar terreno |
| 8:00–9:30 | Validación | Gráficas E3, E5 y E6 |
| 9:30–10:00 | Conclusiones y preguntas | Las 3 conclusiones |

**Preguntas que pueden hacer**
- *¿Por qué no un polinomio de interpolación?* → Runge: con 12 puntos baja a −2.63 m (figura E1).
- *¿Por qué bisección por defecto si es la más lenta?* → Garantiza la convergencia; 22 iteraciones de una función
  barata cuestan microsegundos.
- *¿Por qué el error de RK4 deja de bajar con h muy chico?* → Llega al error de redondeo de punto flotante (~10⁻¹³).
- *¿Qué ecuación no tiene solución exacta?* → El vuelo con arrastre cuadrático (el término |v| acopla x e y).

## 16. Estructura del repositorio

```
golf-colinas-motor-fisico/
├── data/
│   ├── niveles.json              # 3 niveles: puntos de control, inicio, hoyo, par
│   └── resultados/               # tablas CSV de los experimentos (E2–E7) y resumen.txt
├── docs/
│   ├── REPORTE_QA.md             # Reporte de aseguramiento de calidad (entregable 2)
│   ├── capturas/                 # capturas reales del juego
│   └── figuras/                  # gráficas de error y convergencia
├── entregables/                  # perfil + QA (docx/pdf), paper IEEE (pdf/tex), diapositivas (pdf)
├── experimentos/
│   ├── experimentos.py           # E1–E7: genera figuras y tablas
│   └── capturas.py               # capturas del juego sin ventana
├── src/
│   ├── numerics/                 # métodos puros, sin cajas negras
│   │   ├── splines.py            # spline cúbico natural + algoritmo de Thomas
│   │   ├── integracion.py        # Euler, semi-implícito, RK4, trapecio, Simpson
│   │   └── raices.py             # bisección, regula falsi, secante, Newton
│   ├── fisica/
│   │   ├── terreno.py            # terreno = spline (altura, normal, curvatura)
│   │   └── motor.py              # pipeline: integrar → detectar → raíz → rebotar
│   └── ui/
│       └── juego.py              # interfaz Pygame
├── tests/                        # 39 pruebas unitarias (pytest)
├── main.py                       # punto de entrada
├── requirements.txt
└── README.md
```

## 17. Integrantes

| Integrante | GitHub | Aporte principal |
|---|---|---|
| Quispe Mamani, Jose Gabriel | [@J-Gabriel-Quispe-M](https://github.com/J-Gabriel-Quispe-M) | Módulo de raíces, detección de choques, pruebas del motor, reporte QA |
| Ramos Ochochoque, Elkin Eder Brais | [@elkinramos8](https://github.com/elkinramos8) | Módulos de splines e integración, interfaz Pygame, experimentos, paper |

## 18. Referencias

[1] S. C. Chapra and R. P. Canale, *Numerical Methods for Engineers*, 8th ed. New York, NY, USA: McGraw-Hill, 2021.

[2] R. L. Burden, J. D. Faires, and A. M. Burden, *Numerical Analysis*, 10th ed. Boston, MA, USA: Cengage Learning, 2016.

[3] C. de Boor, *A Practical Guide to Splines*, rev. ed. New York, NY, USA: Springer, 2001.

[4] E. Hairer, S. P. Nørsett, and G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed. Berlin, Germany: Springer, 1993.

[5] C. Ericson, *Real-Time Collision Detection*. San Francisco, CA, USA: Morgan Kaufmann, 2005.

[6] I. Millington, *Game Physics Engine Development*, 2nd ed. Burlington, MA, USA: Morgan Kaufmann, 2010.

[7] E. Hairer, C. Lubich, and G. Wanner, *Geometric Numerical Integration*, 2nd ed. Berlin, Germany: Springer, 2006.

[8] W. H. Press, S. A. Teukolsky, W. T. Vetterling, and B. P. Flannery, *Numerical Recipes: The Art of Scientific Computing*, 3rd ed. Cambridge, U.K.: Cambridge Univ. Press, 2007.

## 19. Declaración de uso de Inteligencia Artificial

En este trabajo se utilizó **Claude (Anthropic)** como herramienta de apoyo en estas tareas: **ideación** de la
mecánica del juego, **apoyo en la programación** (revisión y depuración del código de la interfaz y del motor),
**análisis** de los resultados de los experimentos y **corrección de estilo** de este README y del paper. Los
métodos numéricos se verificaron con pruebas propias contra soluciones analíticas (parábola exacta, órdenes
teóricos, balance de energía), y el equipo revisó, ejecutó y validó todo el código y los resultados reportados.
