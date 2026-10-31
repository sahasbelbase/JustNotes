"""Small building blocks shared by the screens, styled by Just Talk's theme (object names in theme.py)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy,
                               QVBoxLayout)

from . import icons

ASSETS = Path(__file__).parent / "assets"
# Speaker colors: you in the accent blue, then colors that differ in lightness as well as hue
SPEAKER_COLORS = ("#2563EB", "#7C3AED", "#0E7C6B", "#B4560F", "#BE185D", "#4D7C0F", "#0369A1", "#9333EA")


def logo_pixmap(size: int) -> QPixmap:
    app = QGuiApplication.instance()
    dpr = max(app.devicePixelRatio() if app else 2.0, 2.0)
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    QSvgRenderer(QByteArray((ASSETS / "logo.svg").read_bytes())).render(painter, QRectF(0, 0, pm.width(), pm.height()))
    painter.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def app_icon() -> QIcon:
    return QIcon(logo_pixmap(256))


def label(text: str = "", name: Optional[str] = None, size: Optional[int] = None, bold: bool = False,
          wrap: bool = False, color: Optional[str] = None, select: bool = False) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    style = []
    if size:
        style.append(f"font-size: {size}px")
    if bold:
        style.append("font-weight: 700")
    if color:
        style.append(f"color: {color}")
    if style:
        lab.setStyleSheet("; ".join(style) + ";")
    lab.setWordWrap(wrap)
    if select:
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


def eyebrow(text: str) -> QLabel:
    """A small upper-case section heading."""
    return label(text.upper(), "eyebrow")


def button(text: str, kind: str = "secondaryBtn", icon: Optional[str] = None, on_click: Optional[Callable] = None,
           icon_color: str = icons.ICON_MUTED) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(kind)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon:
        b.setIcon(icons.icon(icon, color=icon_color, size=15))
        b.setIconSize(QSize(15, 15))
    if on_click:
        b.clicked.connect(on_click)
    return b


class Card(QFrame):
    """A white card with a 12 px radius, like Just Talk's."""

    def __init__(self, name: str = "card", spacing: int = 8, margins: Optional[Tuple[int, int, int, int]] = None):
        super().__init__()
        self.setObjectName(name)
        self.box = QVBoxLayout(self)
        # Just Talk's "card" style already pads by 16 px; other surfaces need their own margin
        self.box.setContentsMargins(*(margins if margins is not None else (0, 0, 0, 0) if name == "card" else (12, 10, 12, 10)))
        self.box.setSpacing(spacing)


class Clickable(QFrame):
    """A frame that acts like a button (a note in the library)."""

    clicked = Signal()

    def __init__(self, name: str = "card"):
        super().__init__()
        self.setObjectName(name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class Segmented(QFrame):
    """A row of mutually exclusive choices, like the language switch."""

    changed = Signal(str)

    def __init__(self, options: Iterable[Tuple[str, str]], current: str, disabled: Iterable[str] = (), tips: dict = None):
        super().__init__()
        self.setObjectName("surfaceRaised")
        self._current = current
        row = QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for key, text in options:
            b = QPushButton(text)
            b.setObjectName("subnavBtn")
            b.setCheckable(True)
            b.setChecked(key == current)
            b.setEnabled(key not in set(disabled))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            if tips and key in tips:
                b.setToolTip(tips[key])
            b.clicked.connect(lambda _=False, k=key: self._on_clicked(k))
            self.group.addButton(b)
            row.addWidget(b)
            self.buttons[key] = b
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def _on_clicked(self, key: str) -> None:
        self._current = key
        self.changed.emit(key)

    @property
    def current(self) -> str:
        return self._current

    def set_current(self, key: str) -> None:
        if key in self.buttons:
            self._current = key
            self.buttons[key].setChecked(True)


def lang_chip(lang: str) -> QLabel:
    text, bg, fg = {"en": ("English", "rgba(59,130,246,0.12)", "#1D4ED8"),
                    "ne": ("नेपाली", "rgba(139,92,246,0.12)", "#6D28D9")}.get(lang, (lang, "rgba(0,0,0,0.06)", "#5F6368"))
    chip = QLabel(text)
    chip.setStyleSheet(f"background: {bg}; color: {fg}; border-radius: 6px; padding: 1px 8px; font-size: 11px; font-weight: 700;")
    return chip


def dot(color: str, size: int = 8) -> QLabel:
    d = QLabel()
    d.setFixedSize(size, size)
    d.setStyleSheet(f"background: {color}; border-radius: {size // 2}px;")
    return d


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def seconds(at: str) -> float:
    parts = [int(p) for p in at.split(":")]
    total = 0
    for p in parts:
        total = total * 60 + p
    return float(total)


def when(created: float) -> str:
    """"Today 10:02", "Yesterday 16:30", "Mon 14:00" or "12 Oct"."""
    t, now = time.localtime(created), time.localtime()
    days = (time.mktime(now[:3] + (0, 0, 0, 0, 0, -1)) - time.mktime(t[:3] + (0, 0, 0, 0, 0, -1))) / 86400
    hm = time.strftime("%H:%M", t)
    if days < 1:
        return f"Today {hm}"
    if days < 2:
        return f"Yesterday {hm}"
    if days < 7:
        return time.strftime("%a ", t) + hm
    return time.strftime("%-d %b %Y", t)


def day_group(created: float) -> str:
    w = when(created)
    if w.startswith("Today"):
        return "Today"
    if w.startswith("Yesterday"):
        return "Yesterday"
    t, now = time.localtime(created), time.localtime()
    days = (time.mktime(now[:3] + (0, 0, 0, 0, 0, -1)) - time.mktime(t[:3] + (0, 0, 0, 0, 0, -1))) / 86400
    return "Earlier this week" if days < 7 else time.strftime("%B %Y", t)


def speaker_name(label_: str, names: dict, you: Optional[str] = None) -> str:
    """"S2" -> the name the user gave, else "Speaker 2"."""
    if names.get(label_):
        return names[label_]
    m = re.fullmatch(r"S(\d+)", label_ or "")
    return f"Speaker {m[1]}" if m else (label_ or "")


def deadline(when: Optional[str]) -> str:
    """"By Friday" for a date; a deadline already said as a phrase ("immediately", "next meeting",
    "before the launch") is shown as said."""
    when = (when or "").strip()
    if not when:
        return "No date given"
    phrases = ("by ", "before ", "after ", "next", "this ", "within ", "in ", "on ", "at ", "during ", "until ", "end ",
               "immediately", "now", "asap", "soon", "today", "tonight", "tomorrow", "later")
    return when[:1].upper() + when[1:] if when.lower().startswith(phrases) else f"By {when}"


def with_names(text: str, names: dict) -> str:
    """Speaker labels the notes model copied from the transcript ("S2 will...") shown as names."""
    return re.sub(r"\bS(\d+)\b", lambda m: speaker_name(m[0], names), text or "")


def clear(layout: QLayout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        if item.widget() is not None:
            item.widget().deleteLater()
        elif item.layout() is not None:
            clear(item.layout())


def hline() -> QFrame:
    f = QFrame()
    f.setObjectName("hairline")
    f.setFixedHeight(1)
    f.setStyleSheet("background: rgba(0,0,0,0.06); max-width: 16777215px;")
    return f
