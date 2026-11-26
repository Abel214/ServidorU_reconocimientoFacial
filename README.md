# Reconocimiento Facial — Abel Mora

Proyecto de evaluación de reconocimiento facial con redes ligeras (**MobileFaceNet**, **ShuffleFaceNet** y **GhostFaceNetV2**) sobre el dataset **ORL (AT&T)**, en distintas condiciones de imagen: original, degradada (escala x2 / x4) y mejorada con técnicas de super-resolución (SRCNN / Lite-ESRGAN) o contraste local (CLAHE). Todo se ejecuta en **CPU**.

El entregable final es una **web estática** (`web/`) que muestra resultados **precalculados**: la web **no ejecuta modelos** en el navegador. La app Streamlit (`app.py`) sigue disponible pero está en estado **LEGADO**.

---

## Estructura del proyecto

```
Proyecto U/
├── app.py                     # App Streamlit (LEGADO; solo UI, una función main)
├── requirements.txt           # Dependencias Python
├── utils/
│   ├── inference.py           # Registro de checkpoints y lógica de carga/predicción
│   └── validation.py          # Utilidades de validación
├── models/
│   ├── architecture.py        # Definiciones de las redes
│   └── checkpoints/           # Pesos .pth por familia
│       ├── Pesos MobileFacenet/
│       ├── Pesos ShuffleFacenet/
│       └── Pesos GhostFacenetV2/
├── dataset/
│   ├── ORL_limpio/            # {Training,Testing}/s{1..40}/*.png
│   ├── Degradacion/           # ORL_escala{2,4}/
│   └── Tecnica De mejora de imagen/   # ORL_{CLAHE,SuperResolution,LiteESRGAN}_{x2,x4}/
├── scripts/
│   ├── validate_accuracy.py   # 45 checkpoints × su condición vs referencia (±2.5 pp)
│   └── export_predictions.py  # Genera web/data/predictions/ + web/img/
├── web/                       # Entregable final (HTML/CSS/JS vanilla + JSON)
│   ├── index.html             # Demo: conjunto → sujeto → modelo/experimento → resultado
│   ├── guia.html              # Página «¿Cómo funciona?» (glosario + recorrido de 6 pasos)
│   ├── css/styles.css
│   ├── js/app.js              # Lógica de la demo (reglas de negocio)
│   ├── js/guia.js             # Navegación del recorrido de la guía
│   ├── data/                  # config.json + 45 JSON de predicciones (690 predicciones)
│   ├── img/                   # Imágenes de Testing (90 PNG)
│   └──imagenes/               # Imágenes ilustrativas de la guía
└── docs/
    └── guia_pasos.md          # Fuente editable de los textos de los pasos de la guía
```

---

## Requisitos e instalación

Se recomienda un entorno virtual propio (el Python global no tiene torch; la venv del repo incluye `torch`, `streamlit`, `opencv-python`, `pandas`, `pillow`, `numpy`):

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Uso

### App Streamlit (LEGADO)

```powershell
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

La app reconoce 40 sujetos y limita su interfaz a los 10 primeros (`MAX_SUJETOS_UI`). Selecciona conjunto de prueba, sujeto, modelo y experimento; la carga de pesos es **estricta** (falla ante cualquier clave inesperada del checkpoint).

### Web estática (entregable final)

Servir con cualquier servidor estático, siempre desde `web/` (rutas 100 % relativas):

```powershell
python -m http.server 8000 --directory web
# abrir http://localhost:8000
```

- **`index.html`** — demo del flujo en 4 pasos: conjunto de prueba → sujeto (s1–s10) → modelo y experimento → resultado. Las predicciones provienen de JSON precalculados; la precisión mostrada es la **de referencia** (tesis), etiquetada como tal y nunca recalculada con las 10 imágenes.
- **`guia.html`** — página informativa «¿Cómo funciona?»: objetivo, glosario con ecuaciones en MathML nativo y un recorrido animado de 6 pasos (navegación con botones o teclado ←/→, control Pausar/Reanudar, respeta `prefers-reduced-motion`).

## Scripts de verificación e exportación

```powershell
# Auditar los 45 checkpoints contra los accuracies de referencia (±2.5 pp)
& .\.venv\Scripts\python.exe scripts\validate_accuracy.py

# Exportar predicciones e imágenes para la web
& .\.venv\Scripts\python.exe scripts\export_predictions.py --copy-images
& .\.venv\Scripts\python.exe scripts\export_predictions.py --stats

# Otros flags: --dry-run, --only <filtro>
```

Estado de la auditoría: **44 de 45 checkpoints** coinciden con la referencia. La excepción pendiente es `MobileFaceNet · SR x2 (CE)` (checkpoint `_v2.pth`, mide 35 % en vivo vs 92,5 % reportado); la web lo refleja con una nota de divergencia y la marca `verificado: false` en `web/data/config.json`.

## Reglas de negocio de la web

Las implementa `web/js/app.js`; documentadas con detalle en `AGENTS.md`:

1. La precisión mostrada es siempre la de referencia, nunca recalculada.
2. Aviso «prueba de generalización, no accuracy oficial» cuando la condición del conjunto difiere de la del checkpoint.
3. Las combinaciones **sin checkpoint** van deshabilitadas con nota; nunca se sustituyen por un «checkpoint más cercano».
4. Confianza < 50 % → «predicción poco fiable».
5. Solo se usan imágenes de **Testing** (una por sujeto), nunca de Training.
6. Accesibilidad: etiquetas en cada selector, `aria-live` en resultados, símbolo + texto (no solo color) para correcto/incorrecto.

## Detalles técnicos relevantes

- **Orden de clases por familia** (verificado empíricamente y definido en `CLASES_POR_FAMILIA`, `utils/inference.py`):
  - MobileFaceNet → índice **numérico** (`idx i` → `s{i+1}`)
  - ShuffleFaceNet / GhostFaceNetV2 → índice **alfabético** (estilo `ImageFolder`: s1, s10, s11, …, s2, …)
  No uniformar los órdenes: reproduciría el bug histórico por el que MobileFaceNet daba 1/40 sobre ORL limpio.
- **Tamaños de entrada**: MobileFaceNet 112 × 92; ShuffleFaceNet y GhostFaceNetV2 112 × 112.
- **Pares red/cabeza**: CE usa los logits del backbone; ArcFace usa `ArcFaceHead(embedding_dim=128, num_classes=40, s=30.0)`.
- Los `.pth` con sufijo `adamw` son experimentos extra con Adam; son notas informativas, no checkpoints principales.
- `DEVICE` está fijado a CPU por diseño del proyecto.

## Documentación interna

- [`AGENTS.md`](AGENTS.md) — convenciones del repo, reglas de negocio completas, estado y pendientes. Leelo antes de modificar código.
- [`DESIGN.md`](DESIGN.md) — sistema de diseño de la web («Ficha de laboratorio»).
- [`PRODUCT.md`](PRODUCT.md) — contexto de producto y decisiones de interfaz.
- [`docs/guia_pasos.md`](docs/guia_pasos.md) — fuente editable de los textos de la guía.

## Pendiente

- Revisar la **licencia del dataset ORL (AT&T)** antes de publicar o distribuir las imágenes de la web.
- Resolver la divergencia activa del checkpoint MobileFaceNet `SR x2 (CE)` (v2) descrita arriba.
