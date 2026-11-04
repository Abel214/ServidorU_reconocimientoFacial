# AGENTS.md — Proyecto U

App Streamlit para evaluar reconocimiento facial (MobileFaceNet / ShuffleFaceNet / GhostFaceNetV2) sobre el dataset ORL (AT&T) en distintas condiciones de imagen. Todo en CPU. Comentarios, UI y mensajes de error en **español** — mantener al editar.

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
- El checkpoint puede ser un dict con claves `model` / `arcface`, o un state_dict plano — `cargar_modelo` maneja ambos y siempre carga con `strict=False` (keys faltantes **fallan en silencio**, no hay error de shape).

## Familias / clases / tamaño de imagen

- Clases = `s1…s40` ordenadas **alfabéticamente** (`NUM_CLASSES = 40`), replicando el orden que vio `ImageFolder` al entrenar. No reordenar ni renombrar sujetos.
- Tamaños de entrada distintos por familia: MobileFaceNet 112×92 (`IMG_HEIGHT`×`IMG_WIDTH`), Shuffle y Ghost 112×112 (`IMG_SIZE_SHUFFLE` / `IMG_SIZE_GHOST`).
- Pares red/cabeza por riesgo de equivocarse:
  - CE: `MobileFaceNet`, `ShuffleFaceNet`, `GhostFaceNetV2` (logits directamente).
  - ArcFace / noDFC: `MobileFaceNet2`, `ShuffleFaceNet2_Arface` (sic, typo con una 'c'), `GhostFaceNetV2_ArcFace(embedding_dim=128, use_dfc=...)`. En inferencia los logits salen de `ArcFaceHead(embedding_dim=128, num_classes=40, s=30.0)`.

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
- El título de la app es "Reconocimiento Facial — Abel Mora"; es un trabajo académico, los nombres de experimentos (Experimento 1–4) y accuracies de `ACCURACY_REFERENCIA` son los reportados en la tesis: no inventar valores.
