"""Render the JN logo (just_notes/app/assets/logo.svg) into AppIcon.icns, with the margin macOS icons use.

    PYTHONPATH=. .venv/bin/python packaging/make_icon.py <out.icns>
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

LOGO = Path(__file__).resolve().parents[1] / "just_notes" / "app" / "assets" / "logo.svg"
MARGIN = 100 / 1024  # Apple's icon grid: the shape sits inside 824 of 1024 pixels


def main(out: Path) -> None:
    app = QGuiApplication.instance() or QGuiApplication(["make_icon", "-platform", "offscreen"])
    renderer = QSvgRenderer(QByteArray(LOGO.read_bytes()))
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "AppIcon.iconset"
        iconset.mkdir()
        for size in (16, 32, 64, 128, 256, 512):
            for scale in (1, 2):
                px = size * scale
                img = QImage(px, px, QImage.Format.Format_ARGB32)
                img.fill(Qt.GlobalColor.transparent)
                p = QPainter(img)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                m = px * MARGIN
                renderer.render(p, QRectF(m, m, px - 2 * m, px - 2 * m))
                p.end()
                img.save(str(iconset / f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"))
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out)], check=True)
    del app


if __name__ == "__main__":
    main(Path(sys.argv[1]))
