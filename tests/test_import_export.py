"""A new Colab export must replace the old one: results of retired runs (old lr) may not survive next to the new ones."""
import os
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "analysis"))
import import_export  # noqa: E402


def _zip(path, name):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, "x")
    return str(path)


def test_new_export_replaces_old(tmp_path, monkeypatch):
    export = tmp_path / "data" / "colab_export"
    monkeypatch.setattr(import_export, "ROOT", str(tmp_path))
    monkeypatch.setattr(import_export, "EXPORT", str(export))
    import_export.main(_zip(tmp_path / "a.zip", "results/item/ALDI__plot_bge__s42__lr3e-05.txt"))
    import_export.main(_zip(tmp_path / "b.zip", "results/item/ALDI__plot_bge__s42__lr0.001.txt"))
    assert os.listdir(export / "results" / "item") == ["ALDI__plot_bge__s42__lr0.001.txt"]
    old = [d for d in os.listdir(tmp_path / "data") if d.startswith("colab_export_old_")]
    assert len(old) == 1 and os.path.exists(tmp_path / "data" / old[0] / "results/item/ALDI__plot_bge__s42__lr3e-05.txt")
