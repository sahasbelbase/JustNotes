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
if swiftc -O -o build/bin/apple_fm just_notes/notes/apple_fm.swift 2>/dev/null; then
    echo "    compiled apple_fm"
else
    echo "    skipping apple_fm (FoundationModels SDK not available on this macOS)"
    rm -f build/bin/apple_fm
fi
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
# Sign nested helpers and Mach-O binaries individually so --identifier isn't stamped onto nested code.
while IFS= read -r -d '' helper; do
    base="$(basename "$helper")"
    codesign --force --sign "$SIGN_IDENTITY" --identifier "com.justnotes.desktop.${base//_/-}" "$helper"
done < <(find "$APP/Contents" -type f \( -name "apple_fm" -o -name "call_audio" \) -print0)

while IFS= read -r -d '' bin; do
    codesign --force --sign "$SIGN_IDENTITY" "$bin"
done < <(find "$APP/Contents" -type f \( -name "*.dylib" -o -name "*.so" \) -print0)

while IFS= read -r -d '' fw; do
    codesign --force --sign "$SIGN_IDENTITY" "$fw"
done < <(find "$APP/Contents" -depth -type d \( -name "*.framework" -o -name "*.app" \) ! -path "$APP" -print0)

codesign --force --sign "$SIGN_IDENTITY" --entitlements packaging/mac/entitlements.plist \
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
