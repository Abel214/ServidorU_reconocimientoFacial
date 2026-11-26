"""
Valida los checkpoints del proyecto contra ACCURACY_REFERENCIA (tesis).

Evalúa los 45 checkpoints de CHECKPOINTS sobre su conjunto completo
(los 40 sujetos de Testing, 1 imagen por sujeto) usando utils/inference.py
(cargar_modelo + predecir), y compara con el accuracy de referencia.

Uso (venv del repo):
  & .venv/Scripts/python.exe scripts/validate_accuracy.py [--only CLAVE]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.inference import (  # noqa: E402
    ACCURACY_REFERENCIA,
    ARQUITECTURA_POR_CONDICION,
    CHECKPOINTS,
    FAMILIA_POR_CONDICION,
    cargar_modelo,
    predecir,
)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision import transforms  # noqa: E402
from models import architecture  # noqa: E402
from PIL import Image  # noqa: E402

CONFIG_PATH = BASE_DIR / "web" / "data" / "config.json"


def _conjunto_de_condicion(cfg):
    """condicion → dir de Testing ('ORL' → ORL_limpio)."""
    mapa = {}
    for ds in cfg["datasets"].values():
        if ds["condicion"] is not None:
            mapa[ds["condicion"]] = ds["dir"]
    return mapa


def _listar_40(dataset_root: Path) -> list[tuple[str, Path]]:
    imgs = []
    for i in range(1, 41):
        d = dataset_root / f"s{i}"
        fp = next(iter(d.iterdir()))
        imgs.append((f"s{i}", fp))
    return imgs


def _aciertos(modelo, arcface, alternativo, imgs):
    ok_ref = ok_alt = 0
    for real, fp in imgs:
        _, conf, _, sujeto = predecir(modelo, arcface, Image.open(fp).convert("L"))
        ok_ref += sujeto == real
        if alternativo is not None:
            head_alt = alternativo
            with torch.no_grad():
                emb = modelo(_fam_transform(modelo, fp))
                pred_alt = head_alt(emb).argmax(1).item()
            ok_alt += _fam_sujeto(modelo, pred_alt) == real
    return ok_ref, ok_alt


_TR_MOBILE = transforms.Compose([
    transforms.Grayscale(1), transforms.Resize((112, 92)),
    transforms.ToTensor(), transforms.Normalize([0.5], [0.5]),
])
_TR_SQ = transforms.Compose([
    transforms.Grayscale(1), transforms.Resize((112, 112)),
    transforms.ToTensor(), transforms.Normalize([0.5], [0.5]),
])


def _fam_transform(modelo, fp):
    from models.architecture import GhostFaceNetV2, GhostFaceNetV2_ArcFace, ShuffleFaceNet, ShuffleFaceNet2_Arface
    tr = _TR_SQ if isinstance(modelo, (ShuffleFaceNet, ShuffleFaceNet2_Arface, GhostFaceNetV2, GhostFaceNetV2_ArcFace)) else _TR_MOBILE
    return tr(Image.open(fp).convert("L")).unsqueeze(0)


def _fam_sujeto(modelo, idx):
    from models.architecture import GhostFaceNetV2, GhostFaceNetV2_ArcFace, ShuffleFaceNet, ShuffleFaceNet2_Arface
    from utils.inference import indice_a_sujeto
    if isinstance(modelo, (ShuffleFaceNet, ShuffleFaceNet2_Arface)):
        return indice_a_sujeto(idx, "ShuffleFaceNet")
    if isinstance(modelo, (GhostFaceNetV2, GhostFaceNetV2_ArcFace)):
        return indice_a_sujeto(idx, "GhostFaceNetV2")
    return indice_a_sujeto(idx, "MobileFaceNet")


def _porcentaje(acc_ref: str) -> float:
    return float(acc_ref.replace("%", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", metavar="CLAVE", help="validar solo un checkpoint")
    args = ap.parse_args()

    for s in (sys.stdout, sys.stderr):
        try: s.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError: pass

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cond_dirs = _conjunto_de_condicion(cfg)

    casos = []
    for clave, ruta in CHECKPOINTS.items():
        if args.only and clave != args.only:
            continue
        familia = FAMILIA_POR_CONDICION[clave]
        tipo = ARQUITECTURA_POR_CONDICION[clave]
        cond = "ORL" if clave.startswith("ORL original") else clave.split(" (")[0]
        caso = {
            "clave": clave, "familia": familia, "tipo": tipo,
            "ruta": ruta, "dir": BASE_DIR / cond_dirs["ORL" if cond == "ORL" else cond],
            "ref": ACCURACY_REFERENCIA.get(clave, "—"),
        }
        casos.append(caso)

    print(f"{'checkpoints':<32}{'condicion':<28}{'valid':>7}{'ref':>8}  ¿coincide?")
    print("-" * 88)
    divergencias = []
    t0 = time.time()
    for caso in casos:
        dir_ts = caso["dir"]  # config ya apunta a <dataset>/Testing
        modelo, arcface = cargar_modelo(str(caso["ruta"]), caso["familia"], caso["tipo"])

        # Ghost ArcFace: comprobar también classifier.weight como centros
        alternativo = None
        if caso["tipo"] in ("ArcFace", "noDFC") and caso["familia"] == "GhostFaceNetV2":
            crudo = torch.load(caso["ruta"], map_location="cpu", weights_only=True)
            cw = crudo.get("model", {}).get("classifier.weight")
            if cw is not None:
                alternativo = architecture.ArcFaceHead(embedding_dim=128, num_classes=40, s=30.0)
                alternativo.load_state_dict({"weight": cw})
                alternativo.eval()

        imgs = _listar_40(dir_ts)  # config ya apunta a <dataset>/Testing
        ok_ref, ok_alt = _aciertos(modelo, arcface, alternativo, imgs)
        vivo = 100 * ok_ref / len(imgs)
        extra = f"   [classifier.weight: {100 * ok_alt / len(imgs):.1f}%]" if alternativo else ""
        ref = _porcentaje(caso["ref"]) if caso["ref"] != "—" else None
        coincide = ref is not None and abs(vivo - ref) <= 2.5
        if not coincide:
            divergencias.append((caso["clave"], vivo, caso["ref"]))
        print(f"{caso['clave']:<32}{dir_ts.relative_to(BASE_DIR).parent.name:<28}"
              f"{vivo:>6.1f}%{caso['ref']:>8}  {'OK' if coincide else 'DIVERGE'}{extra}")
        del modelo, arcface

    print("-" * 88)
    print(f"{len(casos)} checkpoints en {(time.time()-t0)/60:.1f} min")
    if divergencias:
        print("\nDIVERGENCIAS (vivo vs tesis, ±2.5 pp):")
        for clave, vivo, ref in divergencias:
            print(f"  {clave:<32} vivo={vivo:.1f}%  ref={ref}")
    else:
        print("\nTodos los checkpoints coinciden con ACCURACY_REFERENCIA (±2.5 pp).")


if __name__ == "__main__":
    main()
