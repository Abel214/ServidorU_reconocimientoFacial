from pathlib import Path
import os

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

from models.architecture import (
    MobileFaceNet,
    MobileFaceNet2,
    ShuffleFaceNet,
    ShuffleFaceNet2_Arface,
    GhostFaceNetV2,
    GhostFaceNetV2_ArcFace,
    ArcFaceHead,
    IMG_HEIGHT,
    IMG_WIDTH,
    IMG_SIZE_SHUFFLE,
    IMG_SIZE_GHOST,          # añadir en architecture.py (p.ej. 112)
    NUM_CLASSES,
)

DEVICE = torch.device("cpu")

# ------------------------------------------------------------------
# Directorios base
# ------------------------------------------------------------------
# BASE_DIR: carpeta que contiene las subcarpetas de pesos.
# Por defecto: <proyecto>/checkpoints
# Se puede sobreescribir con la variable de entorno CHECKPOINTS_BASE
BASE_DIR = Path(
    os.environ.get(
        "CHECKPOINTS_BASE",
        Path(__file__).resolve().parent.parent / "models" / "checkpoints",
    )
)

DIR_MOBILE  = BASE_DIR / "Pesos MobileFacenet"
DIR_SHUFFLE = BASE_DIR / "Pesos ShuffleFaceNet"
DIR_GHOST   = BASE_DIR / "Pesos GhostFacenetV2"

# ------------------------------------------------------------------
# Clases (índice → sujeto) — el ORDEN depende de la familia
# ------------------------------------------------------------------
# IMPORTANTE: las tres familias NO comparten el mismo orden de clases:
#   - MobileFaceNet  → orden NUMÉRICO (s1, s2, …, s40). Verificado: con
#     este orden reproduce exactamente los accuracies de la tesis
#     (100% ORL limpio, 97.5% CLAHE x2 CE, 92.5% CLAHE x2 ArcFace).
#     Con el orden alfabético daba 1/40: era un bug silenciado por
#     load_state_dict(strict=False).
#   - ShuffleFaceNet / GhostFaceNetV2 → orden ALFABÉTICO de ImageFolder
#     (s1, s10, s11, …, s2, s20, …). Verificado con 60–90% de acierto.
# Documentado también en AGENTS.md. No "uniformar" este orden.
def _clases_orden_numerico():
    return [f"s{i}" for i in range(1, NUM_CLASSES + 1)]


def _clases_orden_alfabetico():
    return sorted(_clases_orden_numerico())


CLASES_POR_FAMILIA = {
    "MobileFaceNet": _clases_orden_numerico(),
    "ShuffleFaceNet": _clases_orden_alfabetico(),
    "GhostFaceNetV2": _clases_orden_alfabetico(),
}


def indice_a_sujeto(indice, familia):
    try:
        return CLASES_POR_FAMILIA[familia][indice]
    except KeyError as e:
        raise ValueError(f"Familia no soportada: {familia}") from e
    except IndexError as e:
        raise IndexError(f"Índice {indice} fuera de rango para {familia}") from e


# ------------------------------------------------------------------
# Checkpoints (reorganizados por carpeta de familia)
# ------------------------------------------------------------------
CHECKPOINTS = {
    # ================= MobileFaceNet =================
    "ORL original":           DIR_MOBILE / "best_mobilefacenet_orl.pth",

    # --- CLAHE x2 ---
    "CLAHE x2 (CE)":          DIR_MOBILE / "best_mobilefacenet_experimento2_clahe_x2.pth",
    "CLAHE x2 (ArcFace)":     DIR_MOBILE / "best_mobilefacenet_arcface_experimento3_clahe_x2.pth",

    # --- CLAHE x4 ---
    "CLAHE x4 (CE)":          DIR_MOBILE / "best_mobilefacenet_clahe_x4_experimento2.pth",
    "CLAHE x4 (ArcFace)":     DIR_MOBILE / "best_mobilefacenet_arcface_clahe_x4.pth",

    # --- SR x2 ---
    "SR x2 (CE)":             DIR_MOBILE / "best_mobilefacenet_experimento2_sr_x2_v2.pth",
    "SR x2 (ArcFace)":        DIR_MOBILE / "best_mobilefacenet_arcface_experimento3_sr_x2.pth",

    # --- SR x4 ---
    "SR x4 (CE)":             DIR_MOBILE / "best_mobilefacenet_experimento2_sr_x4.pth",
    "SR x4 (ArcFace)":        DIR_MOBILE / "best_mobilefacenet_arcface_experimento3_sr_x4.pth",

    # --- Lite-ESRGAN x2 ---
    "LE x2 (CE)":             DIR_MOBILE / "best_mobilefacenet_experimento2_le_x2.pth",
    "LE x2 (ArcFace)":        DIR_MOBILE / "best_mobilefacenet_arcface_experimento3_le_x2.pth",

    # --- Lite-ESRGAN x4 ---
    "LE x4 (CE)":             DIR_MOBILE / "best_mobilefacenet_experimento2_le_x4.pth",
    "LE x4 (ArcFace)":        DIR_MOBILE / "best_mobilefacenet_arcface_experimento3_le_x4.pth",

    # ================= ShuffleFaceNet =================
    "ORL original (Shuffle)": DIR_SHUFFLE / "best_shufflefacenet_orl.pth",

    # --- CLAHE x2 ---
    "CLAHE x2 (Shuffle CE)":        DIR_SHUFFLE / "best_shufflefacenet_clahe_x2_experimento2.pth",
    "CLAHE x2 (Shuffle ArcFace)":   DIR_SHUFFLE / "best_shufflefacenet2_clahe_x2_experimento3.pth",

    # --- CLAHE x4 ---
    "CLAHE x4 (Shuffle CE)":        DIR_SHUFFLE / "best_shufflefacenet_clahe_x4_experimento2.pth",
    "CLAHE x4 (Shuffle ArcFace)":   DIR_SHUFFLE / "best_shufflefacenet2_clahe_x4_experimento3.pth",

    # --- SR x2 ---
    "SR x2 (Shuffle CE)":           DIR_SHUFFLE / "best_shufflefacenet_sr_x2_experimento2.pth",
    "SR x2 (Shuffle ArcFace)":      DIR_SHUFFLE / "best_shufflefacenet2_sr_x2_experimento3.pth",

    # --- SR x4 ---
    "SR x4 (Shuffle CE)":           DIR_SHUFFLE / "best_shufflefacenet_sr_x4_experimento2.pth",
    "SR x4 (Shuffle ArcFace)":      DIR_SHUFFLE / "best_shufflefacenet2_sr_x4_experimento3.pth",

    # --- Lite-ESRGAN x2 ---
    "LE x2 (Shuffle CE)":           DIR_SHUFFLE / "best_shufflefacenet_le_x2_experimento2.pth",
    "LE x2 (Shuffle ArcFace)":      DIR_SHUFFLE / "best_shufflefacenet2_le_x2_experimento3.pth",

    # --- Lite-ESRGAN x4 ---
    "LE x4 (Shuffle CE)":           DIR_SHUFFLE / "best_shufflefacenet_le_x4_experimento2.pth",
    "LE x4 (Shuffle ArcFace)":      DIR_SHUFFLE / "best_shufflefacenet2_le_x4_experimento3.pth",

    # ================= GhostFaceNetV2 =================
    "ORL original (Ghost)":         DIR_GHOST / "best_ghostfacenet_orl.pth",

    # --- CLAHE x2 ---
    "CLAHE x2 (Ghost CE)":          DIR_GHOST / "best_ghostfacenet_clahe_x2_experimento2.pth",
    "CLAHE x2 (Ghost ArcFace)":     DIR_GHOST / "best_ghostfacenet_arcface_clahe_x2_experimento3.pth",
    "CLAHE x2 (Ghost noDFC)":       DIR_GHOST / "best_ghostfacenet_noDFC_clahe_x2_experimento4.pth",

    # --- CLAHE x4 ---
    "CLAHE x4 (Ghost CE)":          DIR_GHOST / "best_ghostfacenet_clahe_x4_experimento2.pth",
    "CLAHE x4 (Ghost ArcFace)":     DIR_GHOST / "best_ghostfacenet_arcface_clahe_x4_experimento3.pth",
    "CLAHE x4 (Ghost noDFC)":       DIR_GHOST / "best_ghostfacenet_noDFC_clahe_x4_experimento4.pth",

    # --- SR x2 ---
    "SR x2 (Ghost CE)":             DIR_GHOST / "best_ghostfacenet_SR_x2_experimento2.pth",
    "SR x2 (Ghost ArcFace)":        DIR_GHOST / "best_ghostfacenet_arcface_SR_x2_experimento3.pth",
    "SR x2 (Ghost noDFC)":          DIR_GHOST / "best_ghostfacenet_noDFC_SR_x2_experimento4.pth",

    # --- SR x4 ---
    "SR x4 (Ghost CE)":             DIR_GHOST / "best_ghostfacenet_SR_x4_experimento2.pth",
    "SR x4 (Ghost ArcFace)":        DIR_GHOST / "best_ghostfacenet_arcface_SR_x4_experimento3.pth",
    "SR x4 (Ghost noDFC)":          DIR_GHOST / "best_ghostfacenet_noDFC_SR_x4_experimento4.pth",

    # --- Lite-ESRGAN x2 ---
    "LE x2 (Ghost CE)":             DIR_GHOST / "best_ghostfacenet_LE_x2_experimento2.pth",
    "LE x2 (Ghost ArcFace)":        DIR_GHOST / "best_ghostfacenet_arcface_LE_x2_experimento3.pth",
    "LE x2 (Ghost noDFC)":          DIR_GHOST / "best_ghostfacenet_noDFC_LE_x2_experimento4.pth",

    # --- Lite-ESRGAN x4 ---
    "LE x4 (Ghost CE)":             DIR_GHOST / "best_ghostfacenet_LE_x4_experimento2.pth",
    "LE x4 (Ghost ArcFace)":        DIR_GHOST / "best_ghostfacenet_arcface_LE_x4_experimento3.pth",
    "LE x4 (Ghost noDFC)":          DIR_GHOST / "best_ghostfacenet_noDFC_LE_x4_experimento4.pth",
}

# ------------------------------------------------------------------
# Familia por condición
# ------------------------------------------------------------------
FAMILIA_POR_CONDICION = {}

# MobileFaceNet
for _k in ["ORL original", "CLAHE x2 (CE)", "CLAHE x4 (CE)", "SR x2 (CE)", "SR x4 (CE)",
           "LE x2 (CE)", "LE x4 (CE)",
           "CLAHE x2 (ArcFace)", "CLAHE x4 (ArcFace)", "SR x2 (ArcFace)", "SR x4 (ArcFace)",
           "LE x2 (ArcFace)", "LE x4 (ArcFace)"]:
    FAMILIA_POR_CONDICION[_k] = "MobileFaceNet"

# ShuffleFaceNet
for _k in ["ORL original (Shuffle)",
           "CLAHE x2 (Shuffle CE)", "CLAHE x4 (Shuffle CE)", "SR x2 (Shuffle CE)", "SR x4 (Shuffle CE)",
           "LE x2 (Shuffle CE)", "LE x4 (Shuffle CE)",
           "CLAHE x2 (Shuffle ArcFace)", "CLAHE x4 (Shuffle ArcFace)",
           "SR x2 (Shuffle ArcFace)", "SR x4 (Shuffle ArcFace)",
           "LE x2 (Shuffle ArcFace)", "LE x4 (Shuffle ArcFace)"]:
    FAMILIA_POR_CONDICION[_k] = "ShuffleFaceNet"

# GhostFaceNetV2
for _k in ["ORL original (Ghost)",
           "CLAHE x2 (Ghost CE)", "CLAHE x4 (Ghost CE)", "SR x2 (Ghost CE)", "SR x4 (Ghost CE)",
           "LE x2 (Ghost CE)", "LE x4 (Ghost CE)",
           "CLAHE x2 (Ghost ArcFace)", "CLAHE x4 (Ghost ArcFace)",
           "SR x2 (Ghost ArcFace)", "SR x4 (Ghost ArcFace)",
           "LE x2 (Ghost ArcFace)", "LE x4 (Ghost ArcFace)",
           "CLAHE x2 (Ghost noDFC)", "CLAHE x4 (Ghost noDFC)",
           "SR x2 (Ghost noDFC)", "SR x4 (Ghost noDFC)",
           "LE x2 (Ghost noDFC)", "LE x4 (Ghost noDFC)"]:
    FAMILIA_POR_CONDICION[_k] = "GhostFaceNetV2"

# ------------------------------------------------------------------
# Tipo de cabeza / loss
# ------------------------------------------------------------------
ARQUITECTURA_POR_CONDICION = {}

for _k in ["ORL original", "CLAHE x2 (CE)", "CLAHE x4 (CE)", "SR x2 (CE)", "SR x4 (CE)", "LE x2 (CE)", "LE x4 (CE)"]:
    ARQUITECTURA_POR_CONDICION[_k] = "CE"
for _k in ["CLAHE x2 (ArcFace)", "CLAHE x4 (ArcFace)", "SR x2 (ArcFace)", "SR x4 (ArcFace)",
           "LE x2 (ArcFace)", "LE x4 (ArcFace)"]:
    ARQUITECTURA_POR_CONDICION[_k] = "ArcFace"

for _k in ["ORL original (Shuffle)",
           "CLAHE x2 (Shuffle CE)", "CLAHE x4 (Shuffle CE)", "SR x2 (Shuffle CE)", "SR x4 (Shuffle CE)",
           "LE x2 (Shuffle CE)", "LE x4 (Shuffle CE)"]:
    ARQUITECTURA_POR_CONDICION[_k] = "CE"
for _k in ["CLAHE x2 (Shuffle ArcFace)", "CLAHE x4 (Shuffle ArcFace)",
           "SR x2 (Shuffle ArcFace)", "SR x4 (Shuffle ArcFace)",
           "LE x2 (Shuffle ArcFace)", "LE x4 (Shuffle ArcFace)"]:
    ARQUITECTURA_POR_CONDICION[_k] = "ArcFace"

for _k in ["ORL original (Ghost)",
           "CLAHE x2 (Ghost CE)", "CLAHE x4 (Ghost CE)", "SR x2 (Ghost CE)", "SR x4 (Ghost CE)",
           "LE x2 (Ghost CE)", "LE x4 (Ghost CE)"]:
    ARQUITECTURA_POR_CONDICION[_k] = "CE"
for _k in [
    "CLAHE x2 (Ghost ArcFace)", "CLAHE x4 (Ghost ArcFace)",
    "SR x2 (Ghost ArcFace)",    "SR x4 (Ghost ArcFace)",
    "LE x2 (Ghost ArcFace)",    "LE x4 (Ghost ArcFace)",
]:
    ARQUITECTURA_POR_CONDICION[_k] = "ArcFace"
for _k in ["CLAHE x2 (Ghost noDFC)", "CLAHE x4 (Ghost noDFC)",
           "SR x2 (Ghost noDFC)", "SR x4 (Ghost noDFC)",
           "LE x2 (Ghost noDFC)", "LE x4 (Ghost noDFC)"]:
    ARQUITECTURA_POR_CONDICION[_k] = "noDFC"   

# ------------------------------------------------------------------
# Degradación (técnica, escala)
# ------------------------------------------------------------------
DEGRADACION_POR_CONDICION = {
    "ORL original": None,
    "ORL original (Shuffle)": None,
    "ORL original (Ghost)": None,
}

for _tec in ["CLAHE", "SR", "LE"]:
    for _esc in [2, 4]:
        # MobileFaceNet
        if _tec == "LE":
            DEGRADACION_POR_CONDICION[f"LE x{_esc} (CE)"]      = (_tec, _esc)
            DEGRADACION_POR_CONDICION[f"LE x{_esc} (ArcFace)"] = (_tec, _esc)
        else:
            DEGRADACION_POR_CONDICION[f"{_tec} x{_esc} (CE)"]      = (_tec, _esc)
            DEGRADACION_POR_CONDICION[f"{_tec} x{_esc} (ArcFace)"] = (_tec, _esc)

        # ShuffleFaceNet
        if _tec == "LE":
            DEGRADACION_POR_CONDICION[f"LE x{_esc} (Shuffle CE)"]      = (_tec, _esc)
            DEGRADACION_POR_CONDICION[f"LE x{_esc} (Shuffle ArcFace)"] = (_tec, _esc)
        else:
            DEGRADACION_POR_CONDICION[f"{_tec} x{_esc} (Shuffle CE)"]      = (_tec, _esc)
            DEGRADACION_POR_CONDICION[f"{_tec} x{_esc} (Shuffle ArcFace)"] = (_tec, _esc)

        # GhostFaceNetV2
        for _tipo in ["CE", "ArcFace", "noDFC"]:
            DEGRADACION_POR_CONDICION[f"{_tec} x{_esc} (Ghost {_tipo})"] = (_tec, _esc)

# ------------------------------------------------------------------
# Accuracy de referencia (rellena con los valores reales que tengas)
# ------------------------------------------------------------------
# ------------------------------------------------------------------
# Accuracy de referencia (Fase 2) — según experimentos reportados
# ------------------------------------------------------------------

ACCURACY_REFERENCIA = {
    # ================= MobileFaceNet =================
    "ORL original":        "100.00%",

    "CLAHE x2 (CE)":       "97.50%",
    "CLAHE x2 (ArcFace)":  "92.50%",

    "CLAHE x4 (CE)":       "62.50%",
    "CLAHE x4 (ArcFace)":  "85.00%",

    "SR x2 (CE)":          "92.50%",
    "SR x2 (ArcFace)":     "95.00%",

    "SR x4 (CE)":          "82.50%",
    "SR x4 (ArcFace)":     "95.00%",

    "LE x2 (CE)":          "92.50%",
    "LE x2 (ArcFace)":     "92.50%",

    "LE x4 (CE)":          "90.00%",
    "LE x4 (ArcFace)":     "92.50%",

    # ================= ShuffleFaceNet =================
    # NOTA (2026-11-03): los 5 valores marcados con "logs" provienen de los
    # logs de entrenamiento del autor, que concuerdan con la medición en
    # vivo del checkpoint (validate_accuracy.py, 40/40 sujetos de Testing).
    # Los valores previos de la tabla de tesis eran erróneos para estas 5
    # claves y fueron reemplazados bajo indicación del usuario.
    "ORL original (Shuffle)":       "95.00%",   # logs (antes 100.00%)

    "CLAHE x2 (Shuffle CE)":        "92.50%",   # logs (antes 97.50%)
    "CLAHE x2 (Shuffle ArcFace)":   "92.50%",

    "CLAHE x4 (Shuffle CE)":        "85.00%",   # logs (antes 62.50%)
    "CLAHE x4 (Shuffle ArcFace)":   "90.00%",   # logs (antes 85.00%)

    "SR x2 (Shuffle CE)":           "92.50%",
    "SR x2 (Shuffle ArcFace)":      "95.00%",

    "SR x4 (Shuffle CE)":           "82.50%",
    "SR x4 (Shuffle ArcFace)":      "90.00%",   # logs (antes 95.00%)

    "LE x2 (Shuffle CE)":           "92.50%",
    "LE x2 (Shuffle ArcFace)":      "97.50%",

    "LE x4 (Shuffle CE)":           "92.50%",
    "LE x4 (Shuffle ArcFace)":      "95.00%",

    # ================= GhostFaceNetV2 =================
    "ORL original (Ghost)":         "95.00%",

    "CLAHE x2 (Ghost CE)":          "95.00%",
    "CLAHE x2 (Ghost ArcFace)":     "95.00%",
    "CLAHE x2 (Ghost noDFC)":       "92.50%",

    "CLAHE x4 (Ghost CE)":          "85.00%",
    "CLAHE x4 (Ghost ArcFace)":     "87.50%",
    "CLAHE x4 (Ghost noDFC)":       "82.50%",

    "SR x2 (Ghost CE)":             "95.00%",
    "SR x2 (Ghost ArcFace)":        "95.00%",
    "SR x2 (Ghost noDFC)":          "95.00%",

    "SR x4 (Ghost CE)":             "87.50%",
    "SR x4 (Ghost ArcFace)":        "92.50%",
    "SR x4 (Ghost noDFC)":          "87.50%",

    "LE x2 (Ghost CE)":             "95.00%",
    "LE x2 (Ghost ArcFace)":        "97.50%",
    "LE x2 (Ghost noDFC)":          "95.00%",

    "LE x4 (Ghost CE)":             "95.00%",
    "LE x4 (Ghost ArcFace)":        "97.50%",
    "LE x4 (Ghost noDFC)":          "95.00%",
}
# ------------------------------------------------------------------
# Transformaciones
# ------------------------------------------------------------------
_transform_mobilefacenet = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

_transform_shufflefacenet = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE_SHUFFLE, IMG_SIZE_SHUFFLE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

_transform_ghostfacenet = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE_GHOST, IMG_SIZE_GHOST)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

# ------------------------------------------------------------------
# Cargar modelo
# ------------------------------------------------------------------
# Auditoría de carga: los checkpoints deben encajar EXACTAMENTE.
# Un load_state_dict(strict=False) silencioso enmascaró durante meses dos
# bugs reales (embedding renombrado y cabeza ArcFace perdida en Ghost
# ArcFace). Queda PROHIBIDO cargar pesos sin esta auditoría.
#
# Excepciones permitidas: NINGUNA hoy en día. Si algún checkpoint del
# futuro necesita una, añádela aquí con comentario que explique QUÉ
# checkpoint y POR QUÉ se acepta cada clave:
EXCEPCIONES_AUDITORIA = {
    # "ORL original": {"missing": [], "unexpected": []},
}


def _cargar_estado_auditado(modelo, sd, descripcion, clave_ckpt=None):
    """Carga estricta con auditoría explícita de missing/unexpected."""
    sd = dict(sd)
    claves_modelo = set(modelo.state_dict())
    exc = EXCEPCIONES_AUDITORIA.get(clave_ckpt, {})
    permitir_missing = set(exc.get("missing", []))
    permitir_unexpected = set(exc.get("unexpected", []))

    missing = sorted((claves_modelo - set(sd)) - permitir_missing)
    unexpected = sorted((set(sd) - claves_modelo) - permitir_unexpected)
    if missing or unexpected:
        raise RuntimeError(
            f"Auditoría de carga FALLIDA para {descripcion}:\n"
            f"  missing keys   ({len(missing)}): {missing[:10]}{' …' if len(missing) > 10 else ''}\n"
            f"  unexpected keys({len(unexpected)}): {unexpected[:10]}{' …' if len(unexpected) > 10 else ''}\n"
            f"Si esta combinación es legítima, regístrala en EXCEPCIONES_AUDITORIA."
        )
    # Retirar las excepciones permitidas para que strict=True pase:
    for k in list(sd):
        if k in permitir_unexpected:
            del sd[k]
    # Las "missing" permitidas no pueden pasarse en strict=True; solo se
    # documentan (queda a la vista cuántas son):
    if permitir_missing & set(claves_modelo):
        modelo.load_state_dict(sd, strict=False)
    else:
        modelo.load_state_dict(sd, strict=True)
    return modelo


def _remapear_ghost_arcface(sd):
    """Los .pth de Ghost ArcFace/noDFC guardan el embedding con nombres de
    formato CE (embedding.*, classifier.*) y los centros ArcFace bajo
    top-level 'head'. Remapear embedding→embedding_proj y descartar
    classifier (incluye un bias sobrante que ArcFace no usa)."""
    out = {}
    for k, v in sd.items():
        if k.startswith("classifier."):
            continue
        if k.startswith("embedding."):
            out["embedding_proj." + k[len("embedding."):]] = v
        else:
            out[k] = v
    return out


def cargar_modelo(checkpoint_path, familia, tipo):
    """
    familia : "MobileFaceNet" | "ShuffleFaceNet" | "GhostFaceNetV2"
    tipo    : "CE" | "ArcFace" | "noDFC"
    Carga AUDITADA: lanza error ante cualquier missing/unexpected.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint:\n{checkpoint_path}")

    state_dict = torch.load(checkpoint_path, map_location=DEVICE)
    es_dict_top = isinstance(state_dict, dict)
    sd_model = state_dict.get("model", state_dict) if es_dict_top else state_dict
    descripcion = f"{familia}/{tipo} ← {checkpoint_path.name}"

    # ---------------- CE ----------------
    if tipo == "CE":
        if familia == "MobileFaceNet":
            modelo = MobileFaceNet(num_classes=NUM_CLASSES).to(DEVICE)
        elif familia == "ShuffleFaceNet":
            modelo = ShuffleFaceNet(num_classes=NUM_CLASSES).to(DEVICE)
        elif familia == "GhostFaceNetV2":
            modelo = GhostFaceNetV2(num_classes=NUM_CLASSES).to(DEVICE)
        else:
            raise ValueError(f"Familia no soportada: {familia}")

        _cargar_estado_auditado(modelo, sd_model, descripcion)
        modelo.eval()
        return modelo, None

    # ---------------- ArcFace / noDFC ----------------
    if familia == "MobileFaceNet":
        modelo = MobileFaceNet2(embedding_dim=128).to(DEVICE)
    elif familia == "ShuffleFaceNet":
        modelo = ShuffleFaceNet2_Arface(embedding_dim=128).to(DEVICE)
    elif familia == "GhostFaceNetV2":
        # Los .pth de Ghost ArcFace/noDFC vienen con nombres de formato CE:
        # remapear antes de auditar.
        # arq Ghost ArcFace/noDFC: los pesos del backbone llegan con el
        # nombre 'embedding' (se remapea más abajo, tras extraer los centros)
        modelo = GhostFaceNetV2_ArcFace(
            embedding_dim=128, use_dfc=(tipo != "noDFC")
        ).to(DEVICE)
    else:
        raise ValueError(f"Familia no soportada: {familia}")

    arcface = ArcFaceHead(embedding_dim=128, num_classes=NUM_CLASSES, s=30.0).to(DEVICE)

    # Centros ArcFace: prioridad por estructura del checkpoint.
    #   1) "arcface"  — formato canónico (Mobile/Shuffle ArcFace).
    #   2) "head"     — formato de los .pth de Ghost ArcFace.
    #   3) "criterion" — formato antiguo documentado en el código previo.
    #   4) classifier.weight del modelo (SIN bias) — estructura del Exp. 4
    #      (noDFC, .pth plano): su classifier.weight (40×128) son los centros
    #      ArcFace; el bias es residuo y se descarta. Verificado: dá el
    #      accuracy de tesis (92.5% CLAHE x2); como Linear con bias da 90%.
    #      Si aparece en otro formato, reportarlo antes de aceptarlo.
    sd_arcface, origen_arcface = None, None
    if es_dict_top:
        for fuente in ("arcface", "head", "criterion"):
            candidato = state_dict.get(fuente)
            if isinstance(candidato, dict) and any("weight" in k for k in candidato):
                sd_arcface, origen_arcface = candidato, fuente
                break
        if sd_arcface is None and "classifier.weight" in sd_model:
            sd_arcface = {"weight": sd_model["classifier.weight"]}
            origen_arcface = "classifier.weight (formato noDFC)"
    if sd_arcface is None:
        raise RuntimeError(
            f"No hay centros ArcFace en {checkpoint_path.name} "
            "ni bajo 'arcface' ni 'head' ni 'criterion' ni classifier.weight."
        )
    if "(formato noDFC)" in origen_arcface or "(fallback)" in origen_arcface:
        print(f"AVISO: centros ArcFace tomados de {origen_arcface} en {checkpoint_path.name}")

    # Remapeo del backbone SOLO para la carga del modelo (después de haber
    # extraído los centros): los .pth de Ghost ArcFace guardan el embedding
    # con nombres de formato CE (embedding.*) y el modelo esperará
    # embedding_proj.*.
    if familia == "GhostFaceNetV2":
        sd_model = _remapear_ghost_arcface(sd_model)

    _cargar_estado_auditado(modelo, sd_model, descripcion)
    _cargar_estado_auditado(arcface, sd_arcface, f"{descripcion} [arcface/{origen_arcface}]")

    modelo.eval()
    arcface.eval()
    return modelo, arcface

# ------------------------------------------------------------------
# Predicción
# ------------------------------------------------------------------
def predecir(modelo, arcface, imagen_pil, top_k=5):
    if isinstance(modelo, (ShuffleFaceNet, ShuffleFaceNet2_Arface)):
        transform = _transform_shufflefacenet
        familia = "ShuffleFaceNet"
    elif isinstance(modelo, (GhostFaceNetV2, GhostFaceNetV2_ArcFace)):
        transform = _transform_ghostfacenet
        familia = "GhostFaceNetV2"
    else:
        transform = _transform_mobilefacenet
        familia = "MobileFaceNet"

    tensor = transform(imagen_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        salida = modelo(tensor)
        if arcface is None:
            probs = F.softmax(salida, dim=1).squeeze(0)
        else:
            logits = arcface(salida)
            probs = F.softmax(logits, dim=1).squeeze(0)

    top_probs, top_indices = torch.topk(probs, k=min(top_k, probs.shape[0]))
    top_k_resultados = [(idx.item(), prob.item() * 100) for idx, prob in zip(top_indices, top_probs)]

    clase = top_k_resultados[0][0]
    confianza = top_k_resultados[0][1]
    sujeto = indice_a_sujeto(clase, familia)

    top_k_resultados = [
        (idx, prob, indice_a_sujeto(idx, familia)) for idx, prob, in top_k_resultados
    ]

    return clase, confianza, top_k_resultados, sujeto

# ------------------------------------------------------------------
# Utilidad
# ------------------------------------------------------------------
def numpy_a_pil(imagen_array):
    return Image.fromarray(imagen_array).convert("L")