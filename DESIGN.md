---
name: Reconocimiento Facial — Abel Mora
description: Demo académica de reconocimiento facial sobre ORL (AT&T), web estática con inferencia precalculada.
colors:
  papel: "#EBF7F5"
  papel-alto: "#FBFEFE"
  papel-hundido: "#F4FCFB"
  tinta: "#172B30"
  tinta-media: "#384B50"
  tinta-suave: "#4D5E63"
  linea: "#C3D3D3"
  linea-fuerte: "#8FA6A6"
  borde: "#6C8687"
  pista: "#D3E1E1"
  acento: "#006762"
  acento-fondo: "#D6F2EF"
  ok: "#085C38"
  ok-fondo: "#E1F6E9"
  mal: "#95272E"
  mal-fondo: "#FFEAE9"
  aviso: "#4C520A"
  aviso-fondo: "#F4F9D7"
  aviso-borde: "#848E2D"
  pend: "#354B7E"
  baja: "#904100"
  deshab: "#626B6E"
typography:
  display:
    fontFamily: 'system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif'
    fontSize: "clamp(2rem, 4vw, 2.75rem)"
    fontWeight: 600
    lineHeight: 1.05
    letterSpacing: "-0.025em"
  body:
    fontFamily: 'system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif'
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.5
  body-tight:
    fontFamily: 'system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif'
    fontSize: "0.9375rem"
    fontWeight: 400
    lineHeight: 1.45
  body-small:
    fontFamily: 'system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif'
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: 'system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif'
    fontSize: "0.8125rem"
    fontWeight: 600
    letterSpacing: "0.09em"
  caption:
    fontFamily: 'system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif'
    fontSize: "0.75rem"
    fontWeight: 500
    letterSpacing: "0.06em"
  micro:
    fontFamily: 'system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif'
    fontSize: "0.6875rem"
    fontWeight: 600
    letterSpacing: "0.07em"
  numeric:
    fontFamily: 'system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif'
    fontSize: "1.0625rem"
    fontWeight: 600
    lineHeight: 1.45
  mono:
    fontFamily: 'ui-monospace, "Cascadia Mono", Consolas, "Liberation Mono", monospace'
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.5
rounded:
  none: "0"
spacing:
  xs: "0.35rem"
  sm: "0.6rem"
  md: "1rem"
  lg: "1.75rem"
  xl: "3rem"
components:
  select:
    backgroundColor: "{colors.papel-hundido}"
    textColor: "{colors.tinta}"
    rounded: "{rounded.none}"
    padding: "0.55rem 2.4rem 0.55rem 0.75rem"
    height: "2.75rem"
  panel-resultado:
    backgroundColor: "{colors.papel-alto}"
    textColor: "{colors.tinta}"
    padding: "1.75rem"
  marca:
    backgroundColor: "{colors.papel}"
    textColor: "{colors.tinta-suave}"
    rounded: "{rounded.none}"
    size: "1.75rem"
---

# Design System: Reconocimiento Facial — Abel Mora

## Overview

**Creative North Star: «Ficha de laboratorio»**

Una hoja de identificación biométrica de laboratorio, impresa en papel frío menta, con tinta grafito y el lenguaje visual de una caja de detección facial —esquinas y puntos de *landmarks*— aplicado únicamente al espécimen (la foto). Los datos mandan: el motivo nunca toca la tabla de resultados.

El sistema es académico y sobrio, pero amable: aire generoso, reglas de un píxel, cifras tabulares y un único acento teal reservado para la señal. No hay sombras, ni degradados, ni tarjetas anidadas, ni modo oscuro. La profundidad se expresa por capas tonales de papel, no por elevación.

La web es estática y lee predicciones precalculadas; el diseño debe dejar claro que la precisión mostrada es la reportada por la tesis y no se recalcula con las diez imágenes de la demo.

**Key Characteristics:**
- Paleta pastel luminosa de base menta fría; superficies casi blancas.
- Tinta profunda nunca negra; contraste mínimo 4,5:1 en todo texto.
- Un solo acento teal para foco, barras y marcas de paso.
- Motivos de reconocimiento facial solo en CSS/SVG: esquinas de detección y *landmarks*.
- Estados siempre redundantes: símbolo + texto + color.

## Colors

Paleta «Restrained»: neutros teñidos del mundo menta, un acento de señal y cinco familias semánticas separadas por matiz y luminosidad.

### Primary
- **Teal de señal** (#006762): foco, barras del Top-5, marcas de paso activas, borde de la banda de precisión reportada. Es el único acento de la página.
- **Menta de papel** (#EBF7F5): fondo de página. Es el cian-verde de una caja de detección bajado a papel.

### Secondary (semánticos)
- **Verde acierto** (#085C38 sobre #E1F6E9): veredicto correcto y su fila.
- **Granate fallo** (#95272E sobre #FFEAE9): veredicto incorrecto y errores.
- **Cítrico de aviso** (#4C520A sobre #F4F9D7, borde #848E2D): aviso de generalización. Amarillo-verde, nunca crema.
- **Índigo documentado** (#354B7E): nota de divergencia (pendiente de verificación).
- **Naranja incertidumbre** (#904100): confianza baja.

### Neutral
- **Tinta grafito-teal** (#172B30): texto principal, 13,4:1 sobre el papel.
- **Tinta media** (#384B50): notas, checkpoint, apoyo fuerte.
- **Tinta suave** (#4D5E63): etiquetas, pie, placeholders, texto vacío.
- **Gris sin checkpoint** (#626B6E): opciones y resúmenes deshabilitados; no compite con ningún estado.
- **Línea** (#C3D3D3) y **borde** (#6C8687): hairlines decorativas y bordes de control.
- **Papel alto** (#FBFEFE) y **papel hundido** (#F4FCFB): panel de resultado y campos.

### Named Rules
**La regla del espécimen.** Las esquinas de detección y los *landmarks* solo rodean la foto de Testing; nunca la tabla, los controles ni el texto.

**La regla del acento único.** El teal aparece en foco, barras y marcas de paso; ningún otro elemento decorativo lo usa.

**La regla del contraste.** Todo texto supera 4,5:1 sobre su fondo real, incluidos los estados teñidos.

## Typography

**Display Font:** `system-ui, "Segoe UI", Roboto, "Noto Sans", sans-serif` (sin fuentes externas: la defensa puede ocurrir sin red)
**Body Font:** la misma pila del sistema
**Label/Mono Font:** `ui-monospace, "Cascadia Mono", Consolas, "Liberation Mono", monospace` solo para el nombre del checkpoint

**Character:** Una sola familia de sistema, personalidad construida por escala, *tracking* y cifras tabulares. Sobria, legible y sin dependencias de red.

### Hierarchy
- **Display** (600, `clamp(2rem, 4vw, 2.75rem)`, 1.05, -0.025em): título de la página, una sola vez.
- **Headline** (600, 0.8125rem, mayúsculas, +0.09em): títulos de paso 01–04 y cabecera del resultado.
- **Title** (600, 0.6875rem, mayúsculas, +0.07em): etiquetas de la tabla de reporte.
- **Body** (400, 1rem, 1.5): subtítulo y texto de interfaz; medida máxima 62ch.
- **Body tight** (400, 0.9375rem, 1.45): celdas de la tabla de reporte.
- **Body small** (400, 0.875rem, 1.5): apoyo, avisos, notas y error.
- **Label** (600, 0.8125rem): etiquetas de campo y notas.
- **Caption** (500, 0.75rem, +0.06em, mayúsculas): metadatos del masthead y nota de método.
- **Micro** (600, 0.6875rem, +0.07em, mayúsculas): marcas de paso y etiquetas de la ficha.
- **Numeric** (600, 1.0625rem, tabular): precisión reportada.
- **Verdict** (700, 1.0625rem): `span.ok` / `span.mal`; la frase explicativa continúa en peso normal 400.

### Named Rules
**La regla de las cifras tabulares.** Todo número usa `font-variant-numeric: tabular-nums`; las columnas de probabilidad se alinean a la derecha.

**La regla de tres pesos.** Solo 400, 600 y 700 (700 exclusivo del veredicto).

## Layout

Rejilla de dos columnas en escritorio: protocolo (pasos 1–3) a la izquierda, resultado (paso 4) a la derecha, con proporción aproximada 0,9 / 1,1 y separación `clamp(1.5rem, 3vw, 3rem)`. Contenedor máximo 78rem.

- **Protocolo:** rail vertical de 1px con marcas cuadradas de 1,75rem; los pasos se apilan y el rail los conecta.
- **Resultado:** un único panel de 1px de borde, sin radio ni sombra; dentro conviven aviso, ficha (foto + Top-5) y tabla separadas por hairlines.
- **Ficha:** dos columnas `10.5rem` + resto; la foto fija `aspect-ratio: 92 / 112`.
- **Ritmo vertical:** pasos cada 1,9rem; grupos internos a 0,35–0,6rem; separación entre bloques a 1–1,75rem.
- **Responsive:** a ≤960px pasa a una columna en orden 01→04; a ≤640px la foto baja a 8,75rem y el Top-5 se apila bajo ella; a ≤380px se reduce el padding de la tabla y las columnas del Top-5. Sin scroll horizontal a 320px.

## Elevation & Depth

**Sin sombras.** La profundidad se expresa por capas tonales de papel: `--papel` (fondo), `--papel-alto` (panel) y `--papel-hundido` (campos). Las hairlines de 1px separan bloques; la única línea más gruesa es el borde superior de 2px de la fila de precisión reportada.

### Named Rules
**La regla plana.** Ningún elemento lleva `box-shadow`, desenfoque ni degradado decorativo; el estado se comunica con color de fondo y reglas.

## Shapes

Forma ortogonal estricta: **radio 0** en paneles, controles, marcas y barras. Los únicos círculos del sistema son los símbolos de estado (⊘ sin checkpoint, ◐ divergencia) y los puntos del SVG de *landmarks*. Las esquinas de detección son cuatro ángulos de 0,85rem dibujados con gradientes lineales de 1px, pegados al borde de la foto.

## Components

### Selects / Fields
- **Shape:** rectángulo sin radio, borde 1px `--borde`, altura mínima 2,75rem.
- **Default:** fondo `--papel-hundido`, texto `--tinta`, flecha dibujada con dos gradientes.
- **Placeholder:** texto `--tinta-suave` cuando el valor está vacío.
- **Disabled:** texto `--deshab`, borde `--linea`, cursor `not-allowed`.
- **Focus:** anillo de 2px `--acento` con 2px de separación.

### Panel de resultado
- **Shape:** rectángulo sin radio, borde 1px `--linea`, fondo `--papel-alto`.
- **Padding:** `clamp(1rem, 2.5vw, 1.75rem)`.
- **Empty:** borde discontinuo y texto centrado en `--tinta-suave`.

### Ficha (foto + Top-5)
- **Foto:** 10,5rem de ancho (8,75rem en móvil), `aspect-ratio: 92/112`, borde 1px, `image-rendering: pixelated`.
- **Esquinas de detección:** pseudo-elemento del tamaño exacto de la foto, ocho gradientes de 1px en `--acento` al 70 % de opacidad.
- **Top-5:** lista numerada por contador CSS, barra de 0,4rem sobre pista `--pista`, relleno `--acento`.

### Tabla de reporte
- **Filas:** sujeto real, predicción Top-1, confianza, precisión reportada, checkpoint.
- **Veredicto:** fila 2 teñida de `--ok-fondo` o `--mal-fondo` según `.ok` / `.mal`; el símbolo y la palabra van en 700 dentro del span y la explicación («El modelo predice que el sujeto es: sX») sigue en 400.
- **Precisión reportada:** fila 4 sobre `--acento-fondo` con borde superior de 2px `--acento`.
- **Checkpoint:** monoespaciado, `--tinta-media`.

### Aviso de generalización
- Fondo `--aviso-fondo`, borde `--aviso-borde`, texto `--aviso`; triángulo ⚠ dibujado con bordes CSS.
- Se controla con el atributo `hidden`; el CSS garantiza `[hidden] { display: none !important; }`.

### Símbolos de estado (solo CSS)
- **⊘ sin checkpoint:** círculo con barra diagonal en `#nota-experimento`.
- **◐ divergencia:** semicírculo relleno en la nota de divergencia, activado por `:has()` sobre la opción seleccionada.

## Do's and Don'ts

### Do:
- **Do** mantener el contraste de texto ≥4,5:1 sobre el fondo real, incluidos estados teñidos.
- **Do** acompañar cada estado con símbolo + texto, nunca solo color.
- **Do** reservar el teal para foco, barras y marcas de paso.
- **Do** usar cifras tabulares y alineación a la derecha en probabilidades.
- **Do** mantener las esquinas de detección y los *landmarks* solo alrededor de la foto.
- **Do** conservar `[hidden] { display: none !important; }` para que `app.js` siga controlando el aviso.

### Don't:
- **Don't** añadir sombras, degradados decorativos, desenfoque ni glassmorphism.
- **Don't** usar fondos oscuros ni modo oscuro.
- **Don't** usar negro puro (`#000`) como texto principal.
- **Don't** redondear esquinas ni usar chips-píldora.
- **Don't** poner iconos o símbolos como hijos de `#resultado`, `#aviso-generalizacion`, `#estado-carga` o `#nota-experimento`: esos nodos reciben `textContent` o `replaceChildren`. Los símbolos van en pseudo-elementos.
- **Don't** mover el motivo de reconocimiento facial a la tabla o a los controles.
