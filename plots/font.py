"""Locate the manuscript font in a local TeX installation."""
from pathlib import Path
import os
import shutil
import subprocess
import matplotlib.font_manager as fm


def manuscript_font():
    candidates = []
    if os.environ.get("PLM_MANUSCRIPT_FONT"):
        candidates.append(Path(os.environ["PLM_MANUSCRIPT_FONT"]))
    if shutil.which("kpsewhich"):
        result = subprocess.run(["kpsewhich", "TeXGyreTermesX-Regular.otf"], capture_output=True, text=True)
        if result.stdout.strip():
            candidates.append(Path(result.stdout.strip()))
    candidates.extend(Path("/usr/local/texlive").glob("*/texmf-dist/fonts/opentype/public/newtx/TeXGyreTermesX-Regular.otf"))
    candidates.append(Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/newtx/TeXGyreTermesX-Regular.otf"))
    for path in candidates:
        if path.is_file():
            for face in (path, path.with_name("TeXGyreTermesX-Bold.otf"),
                         path.with_name("TeXGyreTermesX-Italic.otf"),
                         path.with_name("TeXGyreTermesX-BoldItalic.otf")):
                if face.is_file():
                    fm.fontManager.addfont(str(face))
            return fm.FontProperties(fname=str(path)).get_name()
    raise FileNotFoundError("Install TeX Live/MacTeX with newtx or set PLM_MANUSCRIPT_FONT to TeXGyreTermesX-Regular.otf.")
