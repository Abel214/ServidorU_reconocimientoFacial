"""
Exporta predicciones del proyecto a JSON estático para web/.

Usa utils/inference.py como única fuente de modelos:
  - cargar_modelo(checkpoint, familia, tipo) + predecir(...)
No toca app.py ni models/architecture.py.

Modo de uso (venv del repo):
  & .venv/Scripts/python.exe scripts/export_predictions.py --dry-run
  & .venv/Scripts/python.exe scripts/export_predictions.py
  & .venv/Scripts/python.exe scripts/export_predictions.py --only "ORL original"
  & .venv/Scripts/python.exe scripts/export_predictions.py --copy-images
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image  # noqa: F401  (conversión de copias a PNG)

BASE_DIR = Path(__file__).resolve().parent.parent  # raíz del proyecto
sys.path.insert(0, str(BASE_DIR))

from utils.inference import (  # noqa: E402
    ARQUITECTURA_POR_CONDICION,
    CHECKPOINTS,
    FAMILIA_POR_CONDICION,
    cargar_modelo,
    predecir,
)

CONFIG_PATH = BASE_DIR / "web" / "data" / "config.json"
PRED_DIR = BASE_DIR / "web" / "data" / "predictions"
IMG_DIR = BASE_DIR / "web" / "img"

_sujo_re = re.compile(r"^s\d+$")


def _slug(nombre: str) -> str:
    """Clave de checkpoint → nombre de archivo ASCII seguro y estable."""
    reemplazos = {
        "ORL original (Shuffle)": "orl_shuffle",
        "ORL original (Ghost)": "orl_ghost",
        "ORL original": "orl",
        "CLAHE x": "clahe", "SR x": "sr", "LE x": "le",
        " (CE)": "_ce", " (ArcFace)": "_arcface", " (noDFC)": "_nodfc",
        " (Shuffle CE)": "_shuffle_ce", " (Shuffle ArcFace)": "_shuffle_arcface",
        " (Ghost CE)": "_ghost_ce", " (Ghost ArcFace)": "_ghost_arcface",
        " (Ghost noDFC)": "_ghost_nodfc",
    }
    out = nombre
    for a, b in reemplazos.items():
        out = out.replace(a, b)
    return out


# ------------------------------------------------------------------
# Trabajos a partir de config.json (fuente de verdad de la web)
# ------------------------------------------------------------------
def _trabajos(cfg: dict, only: str | None) -> list[dict]:
    """
    Devuelve pares (checkpoint, dataset, familia, tipo) sin duplicar:
      - Exp 1 ("todas_9"): checkpoint base × los 9 conjuntos.
      - Exp 2/3/4: cada checkpoint solo sobre su propio conjunto.
    """
    pares: dict[tuple[str, str], dict] = {}
    for modelo, exps in cfg["modelos"].items():
        for exp_nombre, exp in exps.items():
            if exp.get("todas_9"):
                datasets = list(cfg["datasets"])           # los 9
                candidatos = [(ds, (exp["checkpoint"], exp["accuracy"])) for ds in datasets]
            else:
                candidatos = [
                    (ds, (info["checkpoint"], info["accuracy"]))
                    for ds, info in exp["checkpoints"].items()
                ]
            for ds, (ck, acc) in candidatos:
                if only and ck != only:
                    continue
                if (ck, ds) in pares:
                    continue
                pares[(ck, ds)] = {
                    "checkpoint": ck,
                    "dataset": ds,
                    "familia": FAMILIA_POR_CONDICION[ck],
                    "tipo": ARQUITECTURA_POR_CONDICION[ck],
                    "accuracy": acc,
                }
    return sorted(pares.values(), key=lambda t: (t["checkpoint"], t["dataset"]))


# ------------------------------------------------------------------
# Listado de sujetos / imágenes (el mismo criterio que la UI original)
# ------------------------------------------------------------------
def _listar_sujetos(dataset_dir: Path, max_sujetos: int) -> list[Path]:
    if not dataset_dir.is_dir():
        return []
    sujetos = [p for p in dataset_dir.iterdir() if p.is_dir() and _sujo_re.match(p.name)]
    return sorted(sujetos, key=lambda p: int(p.name[1:]))[:max_sujetos]


def _listar_imagenes(directorio: Path, extensiones: set[str]) -> list[Path]:
    if not directorio.is_dir():
        return []
    return sorted(
        (p for p in directorio.iterdir() if p.is_file() and p.suffix.lower() in extensiones),
        key=lambda p: p.name.lower(),
    )


# ------------------------------------------------------------------
# Dry run: valida y cuenta sin cargar modelos
# ------------------------------------------------------------------
def dry_run(trabajos: list[dict], cfg: dict) -> int:
    exts = set(cfg["extensiones_imagen"])
    total, faltan = 0, []
    print(f"{'checkpoint':<32}{'conjunto':<28}{'imgs':>6}")
    print("-" * 70)
    for t in trabajos:
        ckpt_path = Path(CHECKPOINTS[t["checkpoint"]])
        ds_dir = BASE_DIR / cfg["datasets"][t["dataset"]]["dir"]
        sujetos = _listar_sujetos(ds_dir, cfg["max_sujetos"])
        n = sum(len(_listar_imagenes(s, exts)) for s in sujetos)
        estado = "" if ckpt_path.exists() and n else ""
        if not ckpt_path.exists():
            estado = " ¡FALTA EL .pth!"; faltan.append(t["checkpoint"])
        elif n == 0:
            estado = " ¡sin imágenes!"; faltan.append(f"{t['checkpoint']}@{t['dataset']}")
        print(f"{t['checkpoint']:<32}{t['dataset']:<28}{n:>6}{estado}")
        total += n
    print("-" * 70)
    print(f"{len(trabajos)} combinaciones checkpoint×conjunto · {total} predicciones")
    est_min = total * 0.1 / 60
    print(f"estimación CPU: {est_min:.0f}–{total * 0.2 / 60:.0f} min (0,1–0,2 s/imagen)")
    if faltan:
        print("PROBLEMAS:", faltan)
        return 1
    return 0


# ------------------------------------------------------------------
# Copia de imágenes para web/img
# ------------------------------------------------------------------
def copiar_imagenes(cfg: dict) -> tuple[int, float]:
    """Copia Testing → web/img/ convirtiendo SIEMPRE a PNG (los .pgm del
    ORL limpio no se renderizan en browsers). Nombre canónico <stem>.png,
    el mismo que usan las claves del JSON de predicciones."""
    exts = set(cfg["extensiones_imagen"])
    n, mb = 0, 0.0
    for label, ds in cfg["datasets"].items():
        destino_dataset = IMG_DIR / ds["img_dir"]
        for sujeto in _listar_sujetos(BASE_DIR / ds["dir"], cfg["max_sujetos"]):
            destino = destino_dataset / sujeto.name
            destino.mkdir(parents=True, exist_ok=True)
            for img in _listar_imagenes(sujeto, exts):
                destino_archivo = destino / f"{img.stem}.png"
                if not destino_archivo.exists():
                    with Image.open(img) as imagen:
                        imagen.convert("L").save(destino_archivo, "PNG")
                n += 1
                mb += destino_archivo.stat().st_size / 1e6
    print(f"web/img: {n} imágenes PNG ({mb:.1f} MB)")
    return n, mb


# ------------------------------------------------------------------
# Exportación principal
# ------------------------------------------------------------------
def exportar(trabajos: list[dict], cfg: dict) -> None:
    from utils import inference  # garantiza DEVICE/transforms ya definidos

    exts = set(cfg["extensiones_imagen"])
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    cargados: dict[str, tuple] = {}
    total, t0 = 0, time.time()

    # Orden: los checkpoints base primero (exportan los ficheros grandes)
    por_ckpt: dict[str, list[dict]] = {}
    for t in trabajos:
        por_ckpt.setdefault(t["checkpoint"], []).append(t)

    for ck, ts in por_ckpt.items():
        slug = _slug(ck)
        out_path = PRED_DIR / f"{slug}.json"
        doc = {"checkpoint": ck, "accuracy": ts[0]["accuracy"], "datasets": {}}
        recargar = slug not in cargados
        for t in ts:
            if recargar:
                print(f"[{ck}] cargando modelo ({t['familia']}/{t['tipo']})…")
                cargados[slug] = cargar_modelo(
                    str(CHECKPOINTS[ck]), t["familia"], t["tipo"]
                )
                recargar = False
            modelo, arcface = cargados[slug]

            ds_dir = BASE_DIR / cfg["datasets"][t["dataset"]]["dir"]
            seccion = {}
            for sujeto in _listar_sujetos(ds_dir, cfg["max_sujetos"]):
                for img in _listar_imagenes(sujeto, exts):
                    with inference.Image.open(img) as f:
                        imagen_pil = f.convert("L")
                    _, conf, top5, sujeto_pred = predecir(
                        modelo, arcface, imagen_pil, top_k=5
                    )
                    seccion[f"{sujeto.name}/{img.stem}.png"] = {
                        "top1": sujeto_pred,
                        "conf": round(conf, 2),
                        "top5": [[s, round(p, 2)] for _, p, s in top5],
                    }
                    total += 1
            doc["datasets"][t["dataset"]] = seccion
            print(f"  {t['dataset']}: {len(seccion)} imágenes")

        out_path.write_text(
            json.dumps(doc, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        print(f"→ {out_path.relative_to(BASE_DIR)} "
              f"({out_path.stat().st_size / 1024:.0f} KB)")

    dt = time.time() - t0
    print(f"\n{total} predicciones en {dt/60:.1f} min")


# ------------------------------------------------------------------
# --stats: resumen de los JSON generados
# ------------------------------------------------------------------
def estadisticas(cfg: dict) -> None:
    ficheros = sorted(PRED_DIR.glob("*.json"))
    if not ficheros:
        print("No hay JSON de predicciones todavía (pulsa exportar primero).")
        return
    total_pred, total_ok = 0, 0
    print(f"{'fichero':<28}{'conjuntos':>10}{'pred.':>8}{'acierto Top1':>14}{'KB':>7}")
    print("-" * 71)
    for f in ficheros:
        doc = json.loads(f.read_text(encoding="utf-8"))
        n_ok, n = 0, 0
        for seccion in doc["datasets"].values():
            for clave, pred in seccion.items():
                real = clave.split("/")[0]
                n += 1
                n_ok += pred["top1"] == real
        total_pred += n
        total_ok += n_ok
        print(f"{f.name:<28}{len(doc['datasets']):>10}{n:>8}"
              f"{(100 * n_ok / n if n else 0):>13.1f}%"
              f"{f.stat().st_size / 1024:>7.0f}")
    print("-" * 71)
    mb = sum(f.stat().st_size for f in ficheros) / 1e6
    print(f"{len(ficheros)} ficheros · {total_pred} predicciones · "
          f"accuracy Top1 global: {100 * total_ok / total_pred:.1f}% · "
          f"{mb:.2f} MB")


def main() -> int:
    # Consola Windows (cp1252) no imprime ⟶/×/· : forzar UTF-8 en salida.
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="validar y contar sin cargar modelos ni escribir JSON")
    ap.add_argument("--only", metavar="CLAVE",
                    help="exportar solo esta clave de CHECKPOINTS")
    ap.add_argument("--copy-images", action="store_true",
                    help="copia las imágenes de Testing a web/img/ como PNG")
    ap.add_argument("--stats", action="store_true",
                    help="resumen de los JSON ya generados en web/data/predictions")
    args = ap.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    if args.stats:
        estadisticas(cfg)
        return 0

    trabajos = _trabajos(cfg, args.only)

    if not trabajos:
        print("Sin trabajos (¿--only no coincide con ninguna clave?).", file=sys.stderr)
        return 1

    if args.dry_run:
        rc = dry_run(trabajos, cfg)
    else:
        exportar(trabajos, cfg)
        rc = 0
    if args.copy_images:
        copiar_imagenes(cfg)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
