"""Session setup that keeps pytest's scratch tree inside the project.

``--basetemp`` (see ``pyproject.toml``) points the ``tmp_path`` factory at ``.cache/pytest_tmp``,
but pytest creates that directory with a plain ``mkdir`` that does not create parents. The parent
has to exist before the first fixture asks for a ``tmp_path``, and this module is imported before
any test runs, including on a fresh checkout where no cache directory exists yet.
"""

from __future__ import annotations

from pathlib import Path

(Path(__file__).resolve().parents[1] / ".cache").mkdir(exist_ok=True)
