# Reporte de Aseguramiento de Calidad (QA)

**Proyecto:** Golf de Colinas: motor físico 2D con Splines, Integración y Raíces
**Curso:** Métodos Numéricos · Trabajo Final (Guía 11, Versión E)
**Integrantes:** Quispe Mamani, Jose Gabriel · Ramos Ochochoque, Elkin Eder Brais
**Versión evaluada:** `v0.9-beta` → `v1.0`

Todas las pruebas se pueden repetir con:

```bash
python -m pytest -v                      # 39 pruebas unitarias
python experimentos/experimentos.py      # experimentos E1–E7 (figuras y tablas)
```

---

## 1. Alcance de la versión Beta (v0.9-beta)

| Componente | Estado en v0.9-beta | Estado en v1.0 |
|---|---|---|
| Módulo 1: spline cúbico natural + algoritmo de Thomas | ✅ 100 % | ✅ |
| Módulo 2: Euler, Euler semi-implícito, RK4, trapecio, Simpson | ✅ 100 % | ✅ |
| Módulo 3: bisección, regula falsi, secante, Newton | ✅ 100 % | ✅ |
| Motor: vuelo, detección continua de choques, rebote, rodadura, despegue, hoyo | ✅ 100 % | ✅ |
| Interfaz: apuntar, HUD, niveles, editor de terreno, fantasma, exportar CSV/PNG | ⚠️ funcional, con detalles visuales | ✅ pulida (ver §5) |
| Manejo de archivo de niveles corrupto | ❌ cerraba la aplicación | ✅ nivel de respaldo + mensaje |
| Experimentos de validación y capturas | ✅ | ✅ |

## 2. Pruebas unitarias y verificación matemática (V&V)

### 2.1 Interpolación (spline)

Comparación contra funciones analíticas conocidas (`tests/test_splines.py`, experimento E2).

| Prueba | Resultado |
|---|---|
| Pasa por los nodos | error < 10⁻¹² ✅ |
| Condición natural S″(x₀) = S″(xₙ) = 0 | < 10⁻¹² ✅ |
| Continuidad de S, S′ y S″ en los nodos | saltos < 10⁻⁶ ✅ |
| Reproduce una recta y su pendiente | error < 10⁻¹² ✅ |
| f(x) = sen x + 0.3x en [0, 32] con 16 tramos | error absoluto máx. 1.03·10⁻¹, relativo 1.14·10⁻² |
| ídem con 32 tramos | error absoluto máx. 3.30·10⁻³ (÷31 al duplicar los nodos) |
| f = sen x, orden de convergencia (E2) | **4.00** en S, **3.00** en S′ ✅ (teórico 4 y 3) |
| Entradas inválidas: < 3 puntos, x desordenadas, x repetidas, NaN | `ValueError` con mensaje ✅ |

| Tramos (f = sen x) | Error en S | Orden | Error en S′ | Orden |
|---|---|---|---|---|
| 10 | 2.57·10⁻⁵ | 4.12 | 2.50·10⁻⁴ | 3.10 |
| 20 | 1.59·10⁻⁶ | 4.01 | 3.11·10⁻⁵ | 3.01 |
| 40 | 9.92·10⁻⁸ | 4.00 | 3.89·10⁻⁶ | 3.00 |
| 80 | 6.19·10⁻⁹ | 4.00 | 4.86·10⁻⁷ | 3.00 |
| 160 | 3.87·10⁻¹⁰ | 4.00 | 6.07·10⁻⁸ | 3.00 |

### 2.2 Sistemas lineales (algoritmo de Thomas)

| Prueba | Resultado |
|---|---|
| Sistema tridiagonal aleatorio de 30 incógnitas: A·x − b | ‖A·x − b‖∞ < 10⁻¹² ✅ (igual a la eliminación densa) |
| Sistemas del spline de los 3 niveles | cond(A) = 8.3, 10.7 y 6.5; residuo ≤ 3.6·10⁻¹⁵ ✅ |
| Nodos casi repetidos (separación 10⁻⁶ m junto a tramos de 4 m) | cond(A) = 3.4: la matriz del spline es **diagonalmente dominante** y sigue bien condicionada; residuo relativo 6·10⁻¹⁷ ✅ |
| **Matriz mal condicionada:** laplaciano 1D de 4000 incógnitas, cond(A) = 6.5·10⁶ | residuo relativo 3.9·10⁻¹⁴; error en x de 4.1·10⁻¹² ✅ (Thomas es estable con matrices diagonalmente dominantes) |
| Pivote nulo (matriz singular) | `ValueError("Pivote nulo...")` ✅ |

### 2.3 Integración (RK4 y Euler)

**Estudio de convergencia h, h/2, h/4** (tiro con aire, error de posición en t = 2 s frente a una referencia
RK4 con h = 10⁻⁴):

| Paso | Euler | Cociente | RK4 | Cociente |
|---|---|---|---|---|
| h = 1/30 | 2.585·10⁻¹ | — | 1.805·10⁻⁸ | — |
| h/2 = 1/60 | 1.291·10⁻¹ | 2.00 | 1.118·10⁻⁹ | 16.1 |
| h/4 = 1/120 | 6.449·10⁻² | 2.00 | 6.941·10⁻¹¹ | 16.1 |
| **Orden** | | **1.00** | | **4.02** |

Al reducir h a la mitad, el error de Euler se divide entre 2 = 2¹ y el de RK4 entre 16 = 2⁴: coincide con la teoría.

**Ley de conservación** (el equivalente a S + I + R = N del ejemplo de la guía): sin aire ni choques, la energía
mecánica por unidad de masa E = v²/2 + g·y debe ser constante.

| Prueba | Resultado |
|---|---|
| RK4, tiro sin aire, hasta el primer choque | \|E − E₀\| < 10⁻⁶ J/kg ✅ |
| Euler, h = 1/30, 5 s | deriva +0.5·g²h² por paso (gana 8 J/kg) ⚠️ esperado |
| Euler semi-implícito, h = 1/30, 5 s | deriva −0.5·g²h² por paso (pierde 8 J/kg) ⚠️ esperado |
| Oscilador x″ = −x, 50 s | semi-implícito: energía acotada (< 0.05); Euler: crece sin límite ✅ |
| Con aire: E(0) − E(t) = ∫ k\|v\|³ dt (trapecio) | residuo máximo 9.4·10⁻⁴ J/kg de 254.8 J/kg ✅ |
| Cuadratura: trapecio exacto en rectas, Simpson exacto en cúbicas, ∫₀^π sen x dx con 64 tramos | errores < 10⁻¹², < 10⁻¹², < 10⁻⁷ ✅ |

### 2.4 Raíces

| Prueba | Resultado |
|---|---|
| x² − 2 = 0 con los 4 métodos | error < 10⁻⁹ ✅ |
| Iteraciones (tol 10⁻¹²) | Newton ≤ secante < bisección ✅ (cuadrática < superlineal < lineal) |
| Instante de choque sobre suelo plano vs. analítico t = (v_y + √(v_y² + 2g·y₀))/g | error < 10⁻⁷ s con los 4 métodos ✅ |
| Sin cambio de signo en bisección / regula falsi | `ValueError` ✅ |
| Newton con derivada nula | devuelve `convergio = False` sin dividir por cero ✅ |
| Secante o Newton se salen del intervalo | el motor cae a bisección (respaldo) ✅ |

## 3. Pruebas de integración (flujo de punta a punta)

| # | Caso | Pasos | Resultado esperado | Resultado |
|---|---|---|---|---|
| I-1 | Tiro completo en el nivel 1 | cargar JSON → spline → lanzar (16, 6) → simular | entra al hoyo | ✅ `hoyo` en 5.30 s, 3 choques |
| I-2 | Nunca penetra el suelo | tiro (6, 14) con h = 1/30 | holgura mínima ≥ −10⁻⁶ m | ✅ |
| I-3 | Altura del rebote | caída vertical, e = 0.8 | h₂/h₁ = e² = 0.64 | ✅ error < 0.01 |
| I-4 | Tunneling | nivel 2, h = 1/15, tiro (15, 12) desde x = 6 | sin raíces atraviesa la aguja; con raíces choca en 14 < x < 16 | ✅ |
| I-5 | Tunneling estadístico (E6) | 157 tiros al azar que deben chocar | con raíces: 0 % hasta h = 1/20 | ✅ (0.6 % con h = 1/15, ver LIM-01) |
| I-6 | Exportar | tecla `S` | `tiro_*.csv`, `impactos_*.csv`, `captura_*.png` en `exports/` | ✅ |
| I-7 | Editar terreno y volver a jugar | `E`, arrastrar un punto, tirar | el spline se recalcula y la pelota se apoya en la nueva curva | ✅ |
| I-8 | Tiempo real (E7) | RK4, h = 1/240 | física < 16.7 ms por frame | ✅ 0.16 ms |

## 4. Usabilidad y manejo de errores (casos borde)

| Entrada inválida | Comportamiento | Prueba |
|---|---|---|
| Paso h ≤ 0, h > 0.1 o no numérico | `ValueError`; la UI solo ofrece h de una lista válida (1/960 … 1/15) | `test_casos_borde` |
| Integrador inexistente | `ValueError("Integrador desconocido")` | `test_casos_borde` |
| Pelota fuera del mundo | `ValueError("La posición está fuera del mundo")` | `test_casos_borde` |
| Tiro hacia adentro del suelo | mensaje en pantalla "El tiro debe salir hacia arriba del terreno", no se cuenta el golpe | `test_casos_borde` |
| Tiro en pleno vuelo | se ignora (solo se puede golpear la pelota quieta) | `test_casos_borde` |
| Tiro demasiado fuerte | se limita a 26 m/s | `Motor.lanzar` |
| JSON de niveles mal formado, incompleto o inexistente | `ValueError` con el motivo; la UI carga un **nivel de respaldo** y muestra el error | `test_niveles_corruptos` |
| Arrastrar un punto de control más allá de su vecino | se rechaza con un mensaje; el terreno no cambia | `test_terreno_rechaza_puntos_cruzados` |
| Puntos de control con NaN, repetidos o desordenados | `ValueError` al construir el spline | `test_entradas_invalidas` |
| Ventana congelada (dt muy grande) | dt se limita a 1/20 s para que la física no "salte" | `Juego.actualizar` |

## 5. Registro de bugs y plan de corrección (changelog v0.9-beta → v1.0)

| ID | Incidencia | Severidad | Causa | Corrección | Responsable | Estado |
|---|---|---|---|---|---|---|
| BUG-01 | Con h = 1/15 en la interfaz, la pelota no avanzaba a saltos: el paso real era el del frame (1/60) | Alta | `Juego.actualizar` llamaba al motor con el dt del frame | Acumulador de tiempo con paso fijo h | Ramos | ✅ v1.0 |
| BUG-02 | 1 de cada ~100 tiros rápidos atravesaba la aguja aun con raíces | Alta | El muestreo usaba solo la rapidez inicial del paso; al caer, la pelota acelera | Se usa max(\|v₀\|, \|v₁\|) para el número de muestras | Quispe | ✅ v1.0 |
| BUG-03 | El nivel 2 tenía "fosos" junto a la aguja (el suelo bajaba a 2 m) | Media | Oscilación del spline con puntos muy juntos y un salto brusco de altura | Se rediseñó la aguja con puntos intermedios (pendientes graduales) | Ramos | ✅ v1.0 |
| BUG-04 | Un archivo de niveles corrupto cerraba el juego | Media | Excepción sin capturar al iniciar | Nivel de respaldo + mensaje de error | Quispe | ✅ v1.0 |
| BUG-05 | El orden de RK4 salía 1.93 en el experimento E3 | Baja | Los últimos pasos llegan al error de redondeo (~10⁻¹³) | Ajuste por mínimos cuadrados con los 4 primeros pasos (4.02) | Ramos | ✅ v1.0 |
| BUG-06 | Panel del HUD con espacio vacío | Baja | Alto fijo de 232 px | Alto calculado según las filas | Quispe | ✅ v1.0 |
| BUG-07 | `pygame` no se instalaba en Python 3.15 | Media | Sin paquetes binarios para esa versión | Se cambió a `pygame-ce` (misma API) | Ramos | ✅ v1.0 |
| LIM-01 | Un roce tangencial con la punta de la aguja puede no detectarse (0.6 % de los tiros con h = 1/15) | Baja | El contacto dura menos que el espaciado del muestreo | Documentado; mejora futura: muestreo guiado por la curvatura | Quispe | 🔶 abierto |
| LIM-02 | La holgura se mide sobre la tangente local (aproximación) | Baja | Distancia exacta a una cúbica requiere resolver otra ecuación | Exacta en suelo recto; error pequeño si el radio de curvatura > radio de la pelota | Ramos | 🔶 aceptado |
