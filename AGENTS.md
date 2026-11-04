# AGENTS.md — Proyecto U

Proyecto de evaluación de reconocimiento facial (MobileFaceNet / ShuffleFaceNet / GhostFaceNetV2) sobre el dataset ORL (AT&T) en distintas condiciones de imagen. **La app Streamlit (`app.py`) es LEGADO; el entregable final es la web estática en `web/`** (HTML/CSS/JS vanilla + JSON precalculado; ver sección "Web estática" al final). Todo en CPU. Comentarios, UI y mensajes de error en **español** — mantener al editar.

## Comandos

```powershell
& .\.venv\Scripts\python.exe -m streamlit run app.py
# si la venv no existiera: python -m venv .venv && & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No hay lint, typecheck ni CI. Es un repo git con commits propios (`main` local). Verificación y ejecución: usar SIEMPRE la venv del repo — el Python global tiene solo numpy/pandas, pero `.venv\Lib\site-packages` tiene `torch 2.15`, `streamlit 1.66`, `opencv-python 5.0`, `pandas 3.1`, `pillow 13`, `numpy 2.5`. PowerShell: `& .\.venv\Scripts\activate.ps1` o `& .\.venv\Scripts\python.exe -m streamlit run app.py`.

## Arquitectura real

Flujo: `app.py` (solo UI, una función `main`) → `utils/inference.py` (registros CHECKPOINTS / FAMILIA_POR_CONDICION / ARQUITECTURA_POR_CONDICION / ACCURACY_REFERENCIA + `cargar_modelo` / `predecir`) → `models/architecture.py` (definiciones de redes).

- `models/checkpoints/` NO es código: solo pesos `.pth`, organizados en `Pesos MobileFacenet`, `Pesos ShuffleFacenet`, `Pesos GhostFacenetV2` (Windows ignora case, así que `DIR_SHUFFLE = "Pesos ShuffleFaceNet"` en inference.py funciona igual).
- `utils/preprocessing.py` está **vacío** y `utils/degradation.py` ya no existe (queda su `.pyc` huérfano). No importarlos.
- La app registra checkpoints en el dict `CHECKPOINTS`, pero los pesos reales deben existir en disco (`best_*_experimento{2,3,4}_*.pth`); apuntar a uno inexistente lanza `FileNotFoundError`.
- `cargar_modelo` carga con **auditoría estricta** (`_cargar_estado_auditado`): lanza `RuntimeError` ante cualquier clave missing/unexpected que no esté en `EXCEPCIONES_AUDITORIA` (vacía por defecto; solo añadir entradas con comentario que explique qué checkpoint y por qué). Antes se usaba `strict=False` y enmascaró dos bugs reales (orden de clases y cabeza ArcFace perdida); no volver atrás.

## Familias / clases / tamaño de imagen

- Clases = `s1…s40` (`NUM_CLASSES = 40`). **El orden índice→clase depende de la familia** (verificado empíricamente, 2026-11-03, con `validate_accuracy.py`):

  | familia          | orden índice→clase       | verificación |
  |------------------|--------------------------|--------------|
  | MobileFaceNet    | **NUMÉRICO** (`idx i` → `s{i+1}`) | 40/40 ORL, 39/40 CLAHE x2, 37/40 CLAHE x2 ArcFace = tesis exacta |
  | ShuffleFaceNet   | **ALFABÉTICO** (ImageFolder: s1, s10, s11, …, s2, s20, …) | accuracies de tesis con este orden |
  | GhostFaceNetV2   | **ALFABÉTICO** (ImageFolder) | ídem |

  Implementado en `CLASES_POR_FAMILIA` (inference.py). **No "uniformar"** a un solo orden: reproduciría el bug que hizo que Mobile diera 1/40 sobre ORL limpio.
- Tamaños de entrada distintos por familia: MobileFaceNet 112×92 (`IMG_HEIGHT`×`IMG_WIDTH`), Shuffle y Ghost 112×112 (`IMG_SIZE_SHUFFLE` / `IMG_SIZE_GHOST`).
- Pares red/cabeza por riesgo de equivocarse:
  - CE: `MobileFaceNet`, `ShuffleFaceNet`, `GhostFaceNetV2` (logits directamente).
  - ArcFace / noDFC: `MobileFaceNet2`, `ShuffleFaceNet2_Arface` (sic, typo con una 'c'), `GhostFaceNetV2_ArcFace(embedding_dim=128, use_dfc=...)`. En inferencia los logits salen de `ArcFaceHead(embedding_dim=128, num_classes=40, s=30.0)`.

## Formato de cada `.pth` (estructura real, verificada 2026-11-03)

| familia/tipo            | estado dict top-level                        | backbone                          | centros ArcFace en… |
|-------------------------|----------------------------------------------|-----------------------------------|---------------------|
| Mobile/Shuffle ArcFace  | `{model, arcface}`                           | nombres canónicos (`embedding_proj.*`) | `arcface` |
| Ghost ArcFace           | `{model, head}`                              | nombres formato CE (`embedding.*` + `classifier.*`) → **remapear** `embedding.* → embedding_proj.*` y descartar `classifier.*` | `head` (87.5% si se usara classifier.weight: NO es equivalente) |
| Ghost noDFC (Exp. 4)    | **plano** ({stem, stage…, embedding.*, classifier.weight 40×128, classifier.bias 40}) | renombrar como arriba | `classifier.weight` — **son centros ArcFace**, no un Linear; el bias es residuo de entrenamiento (92.5% como centros vs 90.0% como Linear+CE en CLAHE x2) |
| Shuffle SR x4 (adamw)   | plano, formato CE del punto anterior         | renombrar como arriba             | `classifier.weight` |

- Prioridad de extracción de centros en `cargar_modelo`: `arcface` → `head` → `criterion` → `classifier.weight` (fallback con AVISO por consola).
- Los `.pth` con sufijo `adamw` (`best_shufflefacenet_{clahe_x4, sr_x2, sr_x4}_adamw.pth`) son **experimentos extra con Adam, NO alternativas de los checkpoints principales**: no usarlos como mapping principal. Resultados (medidos 2026-11-03, 40 sujetos): CLAHE x4 Adam 82.50 %, SR x2 Adam 92.50 %, SR x4 Adam 92.50 % (nota_extra en config.json).
- La clave `SR x2 (CE)` de Mobile apunta a `best_mobilefacenet_experimento2_sr_x2_v2.pth` (decisión del usuario 2026-11-03); ese checkpoint mide **35.00%** en vivo vs 92.50% de tesis (la única divergencia viva; existe `_sr_x2.pth` con 87.50% pero NO se usa).

## Convención de claves de checkpoint (no obvia)

Cada familia usa un sufijo distinto para la misma condición, construido por `_clave_checkpoint()` en app.py:

| familia     | clave                                        |
|-------------|----------------------------------------------|
| MobileFace  | `CLAHE x2 (CE)`, `CLAHE x2 (ArcFace)`        |
| Shuffle     | `CLAHE x2 (Shuffle CE)`, `CLAHE x2 (Shuffle ArcFace)` |
| Ghost       | `CLAHE x2 (Ghost CE)`, `CLAHE x2 (Ghost noDFC)` |

Base ORL sin degradar: `ORL original`, `ORL original (Shuffle)`, `ORL original (Ghost)`.

Para añadir un modelo/experimento hay que tocar **tres sitios**: `EXPERIMENTOS_POR_MODELO` (app.py) + `CHECKPOINTS` y los tres dicts `*_POR_CONDICION` (inference.py). Las condiciones se nombran `f"{tec} x{esc}"` con `tec ∈ {CLAHE, SR, LE}` y `esc ∈ {2, 4}`.

## Dataset (rutas con espacios y mayúsculas)

```
dataset/
  ORL_limpio/{Training,Testing}/s{1..40}/*.png   → original
  Degradacion/ORL_escala{2,4}/                    → degradadas
  'Tecnica De mejora de imagen'/ORL_{CLAHE,SuperResolution,LiteESRGAN}_{x2,x4}/
```

- La carpeta "Tecnica De mejora de imagen" tiene espacios — **citar siempre las rutas** en PowerShell.
- `listar_sujetos()` busca un subdirectorio `Testing/testing/Test/test`; si no existe cae al raíz del dataset. Ojo: cae al raíz, no falla.
- La UI limita sujetos a `s1…s10` (`MAX_SUJETOS_UI`) aunque el dataset tiene 40 — es intencional.
- El accuracy de una condición sólo es comparable al accuracy de referencia si dataset = condición del modelo; si difieren es una prueba de generalización (la app ya avisa con `st.warning`).

## Gotchas varios

- `DEVICE = torch.device("cpu")` está hardcodeado en inference.py; no usar CUDA aunque esté disponible.
- `CHECKPOINTS_BASE` (var. entorno) redirige el directorio de pesos; útil si se mueven los checkpoints.
- `validation.py` carga un CascadeClassifier de Haar de OpenCV con ojo al primer import — requiere `opencv-python`.
- El título de la app es "Reconocimiento Facial — Abel Mora"; es un trabajo académico, los nombres de experimentos (Experimento 1–4) y los accuracies de `ACCURACY_REFERENCIA`/`web/data/config.json` son los de la tesis: no inventar valores.
- **Fuente de los accuracies de Shuffle (2026-11-03)**: 5 valores fueron corregidos bajo indicación del usuario, porque los **logs de entrenamiento del autor** (que coinciden con la medición en vivo del checkpoint, 40/40 sujetos) difieren de la tabla de la tesis: ORL original (Shuffle) 95.00 (antes 100.00); CLAHE x2 (Shuffle CE) 92.50 (antes 97.50); CLAHE x4 (Shuffle CE) 85.00 (antes 62.50); CLAHE x4 (Shuffle ArcFace) 90.00 (antes 85.00); SR x4 (Shuffle ArcFace) 90.00 (antes 95.00). En config.json están marcados `"verificado": true`. Con esos valores, el modelo **base** de Shuffle sobre cada conjunto coincide **6/6 exacto** con los logs (CLAHE x2 75.00, CLAHE x4 72.50, SR x2 95.00, SR x4 90.00, Lite x2 92.50, Lite x4 90.00).
- Scripts de verificación (usar la venv): `scripts/validate_accuracy.py` (45 checkpoints × su condición vs ACCURACY_REFERENCIA, ±2.5 pp) y `scripts/export_predictions.py` (genera `web/data/predictions/` + `web/img/`, con `--dry-run`, `--only`, `--copy-images`, `--stats`).

## Web estática

- `app.py` es **LEGADO**; el entregable es `web/` (HTML/CSS/JS vanilla + JSON), pensada para servirse de un servidor Linux simple (rutas 100% relativas). La web **no ejecuta modelos**: solo lee predicciones precalculadas con `scripts/export_predictions.py` (fuente: `utils/inference.py`, generado a partir de `web/data/config.json`).
- Estructura real de `web/` (verificada en disco, 2026-11-04):
  ```
  web/
    index.html           (flujo de 4 pasos, aria-live, labels; cabecera con enlace a guia.html)
    css/styles.css       (mínimo a PROPÓSITO; el diseño fino va aparte)
    js/app.js            (lógica: config + carga perezosa + reglas de negocio)
    guia.html            (guía «¿Cómo funciona?»: objetivo, glosario con <details>, recorrido de 6 pasos)
    js/guia.js           (solo navegación del recorrido: Anterior/Siguiente, teclado ←/→, aria-live; sin reglas de negocio)
    data/config.json     (catálogo de datasets/modelos/experimentos/accuracies)
    data/predictions/    (45 JSON con top1/conf/top5 por imagen, 690 predicciones)
    img/                 (90 PNG Testing: 9 conjuntos × 10 sujetos × 1 imagen)
    imagenes/            (4 PNG descargados 2026-11-04, nombres en minúsculas-sin-tildes: orl-sujeto-1.png, srcnn-figura-13.png, clahe.png, lite-esrgan-figura-15.png; PENDIENTE: revisar la licencia de ORL antes de publicar/distribuir)
  ```
- Guía «¿Cómo funciona?» (`web/guia.html`, añadida 2026-11-04): los textos son del usuario, **tal cual** (fuente editable: `docs/guia_pasos.md` para los pasos 1, 3, 4, 5 y 6); el paso 2 usa el párrafo de Super-Resolution que el usuario mapeó. Reglas de la guía: no reescribir/resumir/corregir textos del usuario; los marcadores `[VERIFICAR: …]` se muestran visibles y solo se eliminan si el usuario los quita del archivo .md; NO resolverlos. Objetivo sin punto final (errata del texto fuente, no corregir). Ecuaciones en **MathML nativo** (7): MSE, PSNR, SSIM, LPIPS (categoría «Métricas de calidad de imagen»), Rank-1, EER, TAR. Glosario: 14 entradas con `<details>` en 5 categorías, sin índice (<15). El enlace «¿Cómo funciona?» en la cabecera de `index.html` lleva a `guia.html`; «Volver a la demo» enlaza de vuelta (cabecera y pie de la guía). La aclaración de método (frase exacta del usuario) es fija. Cambios futuros de textos de la guía: solo si el usuario los reenvía.
- Reglas de negocio vigentes (implementadas en `js/app.js`; no romperlas al diseñar):
  1. Flujo de 4 pasos: conjunto → sujeto (s1–s10) → modelo y experimento → resultado; la imagen de Testing se toma automáticamente del JSON.
  2. La precisión mostrada es SIEMPRE la de `ACCURACY_REFERENCIA` (queda fijada en config.json y viaja dentro de cada JSON de predicciones), etiquetada "precisión reportada"; nunca se recalcula con las 10 imágenes.
  3. Aviso "prueba de generalización, no accuracy oficial" con la regla única `dataset.condicion !== checkpoint.condicion` (los conjuntos Degradada tienen `condicion: null` → siempre avisan).
  4. Las 21 combinaciones sin checkpoint van deshabilitadas con la nota "sin checkpoint entrenado para esta condición"; NUNCA sustituir por el "checkpoint más cercano".
  5. `verificado: false` en config.json (SR x2 (CE) de Mobile) se muestra con su `nota_divergencia`.
  6. Confianza < `umbral_confianza` (50 %): "predicción poco fiable".
  7. `nota_extra` (experimentos Adam de Shuffle) solo como nota informativa; no se usan como checkpoints.
  8. Accesibilidad: `<label>` en cada select, resultados en región `aria-live`, correcto/incorrecto con símbolo + texto (no solo color).
  9. Únicamente imágenes de Testing (una por sujeto); nunca Training.
  10. Rutas relativas e IDs en minúsculas-sin-espacios (slugs); JSON en UTF-8.
- Para añadir un modelo/experimento: además de los **tres sitios** de arriba (`EXPERIMENTOS_POR_MODELO` en app.py + `CHECKPOINTS` y los tres dicts `*_POR_CONDICION` en inference.py), actualizar `web/data/config.json` y **re-exportar** (`scripts/export_predictions.py --copy-images` y luego `--stats`, en llamadas separadas: `--stats` corta sin exportar).

## Estado y pendientes

- 45 checkpoints auditados con `validate_accuracy.py`: **44 coinciden** con la referencia (±2.5 pp).
- PENDIENTE: MobileFaceNet `SR x2 (CE)` usa `best_mobilefacenet_experimento2_sr_x2_v2.pth` (es el checkpoint del fine-tuning correcto para la tesis) y mide **35 %** vs 92.5 % reportado; causa sin resolver. Mantener `"verificado": false` en config.json (la web lo muestra con su nota de divergencia); NO cambiar el mapeo al `_sr_x2.pth` (v1) — decisión del usuario 2026-11-03.
- UI de la web: lógica terminada y probada en navegador (flujos correcto, incorrecto, generalización, deshabilitados, notas); diseño «Ficha de laboratorio» aplicado (ver `DESIGN.md`).

## Fase de diseño (Impeccable)

- El diseño se hace con comandos de Impeccable (ver PRODUCT.md).
- Se puede cambiar: HTML estructural (`web/index.html`), `web/css/styles.css`, textos de interfaz.
- NO tocar: `web/js/app.js` (salvo textos de interfaz; ver excepción), `web/data/config.json`, JSON de predicciones, `utils/`, `models/` ni las reglas de negocio anteriores.
- **Excepción autorizada (2026-11-04)**: `web/js/app.js` se modificó **solo en textos de interfaz** — placeholders de los selectores sin guiones y frase del veredicto («✓ correcto.» / «✗ incorrecto.» + «El modelo predice que el sujeto es: sX» en peso normal, añadida como nodo de texto tras el `span.ok`/`span.mal`). No se tocó lógica, selectores, clases ni la estructura general del DOM. Cualquier otro cambio en `app.js` sigue prohibido.
- Tras cada cambio de diseño: `python -m http.server 8000 --directory web` y probar: caso correcto, incorrecto, aviso de generalización, combinación deshabilitada y confianza baja.
- Al terminar: `npx impeccable detect web/`.
