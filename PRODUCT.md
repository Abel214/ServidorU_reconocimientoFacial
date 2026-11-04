# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Actual (transitorio): Streamlit + PyTorch (CPU) — `streamlit run app.py`.
Plataforma duradera decidida por el usuario: **portar la demo a web estática (HTML, CSS, JS, JSON), responsive**. El Streamlit actual se considera transitorio; el trabajo nuevo debe apostar a la web estática u ospitarla cuando el alcance lo pida.

## Users

- Profesores y compañeros de la universidad que evalúan el trabajo (defensa/exposición académica).
- El autor (Abel Mora), presentando la demo en vivo y revisando resultados.

## Product Purpose

Demo de evaluación de reconocimiento facial: muestra cómo las técnicas de mejora de imagen (CLAHE, Super-Resolución, Lite-ESRGAN) afectan la precisión de 3 redes ligeras (MobileFaceNet, ShuffleFaceNet, GhostFaceNetV2) sobre ORL (AT&T), imágenes en escala de grises. Éxito = que un evaluador pueda seguir el experimento en 4 pasos (conjunto de prueba → modelo y experimento → sujeto/imagen fusionados → resultado) y entender qué demuestra cada comparación.

## Positioning

Empareja cada checkpoint entrenado por condición (técnica × escala × pérdida) con su condición de evaluación, y distingue explícitamente "accuracy oficial" de "prueba de generalización" cuando el conjunto evaluado no coincide con el de entrenamiento. (Derivado del código; no confirmado con el usuario.)

## Operating Context

- Entorno: demo académica en CPU; `DEVICE` fijo a CPU en `utils/inference.py`. La web estática NO ejecuta modelos: toda predicción se precalcula con `scripts/export_predictions.py` y la web solo lee JSON en `web/data/predictions/`.
- Datos: `dataset/` con 9 variantes (ORL limpio + Degradación x2/x4 + CLAHE/SR/Lite-ESRGAN ×x2/x4), 40 sujetos s1–s40. La web usa **solo Testing (1 imagen por sujeto, s1–s10 convertidas a PNG en `web/img/`)**; nunca mostrar imágenes de Training.
- Los checkpoints viven en `models/checkpoints/` y los accuracies reportados en `ACCURACY_REFERENCIA` provienen de los experimentos de la tesis (fuente asociada: proyecto LaTeX en `D:\Memory\Pantilla`).
- Resultado mostrado por evaluación: Top-1 correcto/incorrecto, confianza %, Top-5, gráfico de barras y tabla de reporte.

## Capabilities and Constraints

- 4 experimentos: base ORL sin reentrenar, reentrenado Cross-Entropy, PReLU + ArcFace, y sin DFC (solo GhostFaceNetV2).
- Restricción duradera: los accuracies de `ACCURACY_REFERENCIA` y los nombres de Experimento 1–4 deben coincidir con lo reportado en la tesis; no inventar valores.
- Regla confirmada: cuando el conjunto de prueba no coincide con la condición de entrenamiento del modelo, la UI debe indicar "prueba de generalización, no accuracy oficial".
- Flujo de 4 pasos cerrado (confirmado por el usuario; "sujeto" e "imagen" se fusionan porque Testing tiene 1 imagen por sujeto); no añadir pasos. La inferencia se precalcula: la web no ejecuta modelos.
- Preconditions técnicas: clases s1…s40 alfabéticas, tamaños de entrada por familia (112×92 / 112×112) — ver `AGENTS.md`.
- Tono: académico, claro, sobrio y amable (ver Brand Commitments). Prioridad: legibilidad de los datos.

## Brand Commitments

Dirección visual fijada por el usuario para la fase de diseño de `web/` (vinculante):

- **Temática**: reconocimiento facial, tratado de forma sutil; el motivo nunca compite con los datos.
- **Paleta**: pastel luminosa. Sin fondos oscuros y sin modo oscuro.
- **Texto principal**: tono profundo, nunca negro puro; contraste mínimo **4,5:1** sobre cualquier fondo.
- **Tono**: académico y sobrio, pero amable.
- **Motivos permitidos**: esquinas de caja de detección alrededor de la foto; puntos o líneas finas tipo *landmarks* como acento. Solo con CSS o SVG inline. Nada que compita con los datos.

## Evidence on Hand

- Checkpoints entrenados reales en `models/checkpoints/` (MobileFacenet, ShuffleFacenet, GhostFacenetV2), dataset completo en `dataset/`.
- Proyecto de tesis con resultados en `D:\Memory\Pantilla` (LaTeX).
- No fabricar: testimonios, benchmarks, usuarios, licencias ni despliegues. Todo dato numérico visible debe venir de `ACCURACY_REFERENCIA` o de una inferencia real.

## Product Principles

1. Legibilidad de los datos primero: la tabla y las métricas son el producto.
2. Solo afirmar lo que la tesis reporta; etiquetar la generalización cuando ocurra.
3. Sobrio y académico: sin ornamentos que compitan con los datos.
4. Responsivo: evaluable igual en proyector o notebook.

## Accessibility & Inclusion

Sin requisito específico confirmado más allá de legibilidad de datos y responsive. Requisito de la dirección visual: el texto principal mantiene un contraste mínimo de **4,5:1** sobre cualquier fondo.

## Open Decisions

- Alcance y arquitectura del port a web estática (¿qué parte de la inferencia se conserva o se precalcula?): sin decidir.
