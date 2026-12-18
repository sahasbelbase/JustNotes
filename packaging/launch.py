"""Entry point for the packaged app (PyInstaller runs this file), and for running from source:
uv run python packaging/launch.py"""

import sys
from pathlib import Path

if not getattr(sys, "frozen", False):  # from source, Python only looks in packaging/: add the project root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from just_notes.app.main import main

sys.exit(main())
