import os

from scripts import paths


def test_get_output_dirs(tmp_path, monkeypatch):
    # Monkeypatch ROOT to a temporary directory to avoid writing to repo
    monkeypatch.setattr(paths, "ROOT", str(tmp_path))

    out = paths.get_output_dir()
    assert os.path.isdir(out)
    assert os.path.isdir(paths.get_data_dir())
    assert os.path.isdir(paths.get_figure_dir())

    # Ensure function returns consistent paths
    assert paths.get_output_dir() == out
