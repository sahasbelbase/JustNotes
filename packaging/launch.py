"""Entry point for the packaged app (PyInstaller runs this file)."""

import sys

from just_notes.app.main import main

sys.exit(main())
