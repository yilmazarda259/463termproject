"""Unpack the Colab export (notebook section 8) and make its splits usable locally.

  python src/analysis/import_export.py path/to/export_for_local.zip

- extracts to data/colab_export/ (a previous export is renamed to data/colab_export_old_<time>/, never merged)
- for every seed: creates a ColdRec-style dataset folder third_party/ColdRec/data/ml_s<seed>/ (ratings csv, cold_user/,
  cold_item/, content npys) so that src/data/fewshot_split.py and src/models/fewshot_baselines.py run on it
  (dataset name ml_s<seed>)
- copies user-cold MF item embeddings to data/emb/
- checks that the Colab seed-42 split equals the local seed-42 split (third_party/ColdRec/data/movielens): the local
  few-shot results combine the local split with the Colab MF backbone, so they must match.
"""
import argparse
import filecmp
import glob
import os
import shutil
import time
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXPORT = os.path.join(ROOT, "data", "colab_export")
COLDREC_DATA = os.path.join(ROOT, "third_party", "ColdRec", "data")


def main(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        if os.path.isdir(EXPORT):   # never unzip over an old export: files of retired runs would survive (old lr)
            old = f"{EXPORT}_old_{time.strftime('%Y%m%d-%H%M%S')}"
            os.rename(EXPORT, old)
            print("previous export kept in", os.path.relpath(old, ROOT))
        os.makedirs(EXPORT)
        z.extractall(EXPORT)
    ref = os.path.join(COLDREC_DATA, "movielens")
    for sd in sorted(glob.glob(os.path.join(EXPORT, "splits", "ml_s*"))):
        name = os.path.basename(sd)
        dst = os.path.join(COLDREC_DATA, name)
        os.makedirs(dst, exist_ok=True)
        shutil.copy(os.path.join(sd, f"{name}.csv"), os.path.join(dst, f"{name}.csv"))
        for kind in ("user", "item"):
            shutil.copy(os.path.join(ref, f"movielens_{kind}_content.npy"), os.path.join(dst, f"{name}_{kind}_content.npy"))
        for co in ("cold_user", "cold_item"):
            if os.path.isdir(os.path.join(sd, co)):
                shutil.copytree(os.path.join(sd, co), os.path.join(dst, co), dirs_exist_ok=True)
        print(f"{name}: ColdRec dataset folder -> {os.path.relpath(dst, ROOT)}")
        if name == "ml_s42":
            for co in ("cold_user", "cold_item"):
                for f in ("warm_train.csv", f"{co}_val.csv", f"{co}_test.csv"):
                    a, b = os.path.join(ref, co, f), os.path.join(dst, co, f)
                    if os.path.exists(a) and os.path.exists(b):
                        same = filecmp.cmp(a, b, shallow=False)
                        print(f"  local vs Colab seed-42 {co}/{f}: {'identical' if same else 'DIFFERENT'}")
                        assert same, "Colab and local seed-42 splits differ: local few-shot results are invalid"
    os.makedirs(os.path.join(ROOT, "data", "emb"), exist_ok=True)
    for f in glob.glob(os.path.join(EXPORT, "emb", "*.pt")):
        shutil.copy(f, os.path.join(ROOT, "data", "emb"))
        print("emb:", os.path.basename(f))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    main(ap.parse_args().zip)
