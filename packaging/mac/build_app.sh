#!/usr/bin/env bash
# Build "Just Notes.app" and JustNotes-macOS.dmg in dist/ (adapted from Just Talk's packaging/mac/build_app.sh).
set -e
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p build

echo "--> Icon"
PYTHONPATH=. .venv/bin/python packaging/make_icon.py build/AppIcon.icns

echo "--> Swift helpers"
mkdir -p build/bin
swiftc -O -o build/bin/apple_fm just_notes/notes/apple_fm.swift
swiftc -O -o build/bin/call_audio just_notes/audio/call_audio.swift

echo "--> PyInstaller"
.venv/bin/pyinstaller --clean -y --distpath dist --workpath build/pyinstaller packaging/justnotes.spec

APP="dist/Just Notes.app"
cp packaging/mac/Info.plist "$APP/Contents/Info.plist"
cp build/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"

# Sign after copying Info.plist and the icon so the seal is valid. A stable certificate keeps the
# microphone and speech permissions across rebuilds; without one, macOS asks again after each build.
SIGN_IDENTITY="-"
for NAME in "JustNotes Development" "JustTalk Development"; do  # Just Talk's own certificate, only read
    if security find-identity -v -p codesigning | grep -q "\"$NAME\""; then SIGN_IDENTITY="$NAME"; break; fi
done
echo "--> Signing with: $SIGN_IDENTITY"
codesign --force --deep --sign "$SIGN_IDENTITY" --entitlements packaging/mac/entitlements.plist \
    --identifier "com.justnotes.desktop" "$APP"
echo "=== Built: $PROJECT_DIR/$APP ==="

# A disk image with a drag-to-Applications link, as Just Talk ships
DMG="dist/JustNotes-macOS.dmg"
STAGING="dist/dmg_staging"
rm -rf "$STAGING" "$DMG"
mkdir -p "$STAGING"
cp -R "$APP" "$STAGING/"
ln -s /Applications "$STAGING/Applications"
hdiutil create -volname "Just Notes" -srcfolder "$STAGING" -ov -format UDZO "$DMG" > /dev/null
rm -rf "$STAGING"
echo "=== Disk image: $PROJECT_DIR/$DMG ==="
