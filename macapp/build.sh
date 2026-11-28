#!/bin/bash
# Build, sign and (optionally) notarize Checklist.app + Checklist.dmg.
#   macapp/build.sh            -> dist/Checklist.app, dist/Checklist.dmg (signed)
# Notarization runs when a keychain profile named "checklist-notary" exists:
#   xcrun notarytool store-credentials checklist-notary --apple-id YOU@EXAMPLE.COM --team-id 2K5YATYJBQ
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
DIST="$ROOT/dist"
APP="$DIST/Checklist.app"
IDENTITY="${CODESIGN_IDENTITY:-Developer ID Application: Mark Ogata (2K5YATYJBQ)}"
PROFILE="${NOTARY_PROFILE:-checklist-notary}"

rm -rf "$APP" "$DIST/Checklist.dmg"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/bin" "$APP/Contents/Resources/app"

echo "==> compile"
swiftc -O -target arm64-apple-macos13 -o "$APP/Contents/MacOS/Checklist" macapp/main.swift

echo "==> bundle"
cp macapp/Info.plist "$APP/Contents/Info.plist"
cp macapp/loading.html "$APP/Contents/Resources/"
cp "$(command -v uv)" "$APP/Contents/Resources/bin/uv"
cp pyproject.toml uv.lock .python-version "$APP/Contents/Resources/app/"
rsync -a --exclude '__pycache__' --exclude 'runclip.py' --exclude 'annotate.py' stepcheck "$APP/Contents/Resources/app/"

echo "==> icon"
ICONSET="$DIST/AppIcon.iconset"; rm -rf "$ICONSET"; mkdir -p "$ICONSET"
uv run --quiet python - "$ICONSET" <<'PY'
import sys
from PIL import Image, ImageDraw
out = sys.argv[1]
S = 1024
im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
pad = 100  # macOS icon grid: rounded square inside the canvas
d.rounded_rectangle([pad, pad, S - pad, S - pad], radius=185, fill=(255, 255, 255, 255))
r = 300; cx = cy = S // 2
d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(52, 199, 89, 255))
w = 64
pts = [(cx - 135, cy + 5), (cx - 40, cy + 100), (cx + 145, cy - 95)]
d.line(pts, fill="white", width=w, joint="curve")
for p in (pts[0], pts[-1]):
    d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill="white")
for size in (16, 32, 128, 256, 512):
    im.resize((size, size), Image.LANCZOS).save(f"{out}/icon_{size}x{size}.png")
    im.resize((size * 2, size * 2), Image.LANCZOS).save(f"{out}/icon_{size}x{size}@2x.png")
PY
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"
rm -rf "$ICONSET"

echo "==> sign"
codesign --force --timestamp --options runtime --sign "$IDENTITY" "$APP/Contents/Resources/bin/uv"
codesign --force --timestamp --options runtime --entitlements macapp/Checklist.entitlements --sign "$IDENTITY" "$APP"
codesign --verify --deep --strict "$APP"

echo "==> dmg"
STAGE="$DIST/dmg"; rm -rf "$STAGE"; mkdir -p "$STAGE"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
hdiutil create -quiet -volname "Checklist" -srcfolder "$STAGE" -ov -format UDZO "$DIST/Checklist.dmg"
rm -rf "$STAGE"
codesign --force --timestamp --sign "$IDENTITY" "$DIST/Checklist.dmg"

# Notary credentials: an App Store Connect API key (from the private signing folder, never this repo),
# or a notarytool keychain profile.
SIGNING_ENV="${SIGNING_ENV:-$HOME/Documents/vibe-research-signing/config.env}"
[ -f "$SIGNING_ENV" ] && source "$SIGNING_ENV"
NOTARY=()
if [ -n "${NOTARY_API_KEY:-}" ] && [ -f "$NOTARY_API_KEY" ] && [ -n "${NOTARY_KEY_ID:-}" ] && [ -n "${NOTARY_ISSUER_ID:-}" ]; then
  NOTARY=(--key "$NOTARY_API_KEY" --key-id "$NOTARY_KEY_ID" --issuer "$NOTARY_ISSUER_ID")
elif xcrun notarytool history --keychain-profile "$PROFILE" >/dev/null 2>&1; then
  NOTARY=(--keychain-profile "$PROFILE")
fi
if [ ${#NOTARY[@]} -gt 0 ]; then
  echo "==> notarize"
  # Poll ourselves: Apple's status endpoint sometimes returns transient 403s that kill `--wait`.
  SUB=$(xcrun notarytool submit "$DIST/Checklist.dmg" "${NOTARY[@]}" --output-format json | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
  echo "submission $SUB"
  for _ in $(seq 1 90); do
    STATUS=$(xcrun notarytool info "$SUB" "${NOTARY[@]}" 2>/dev/null | awk '/status:/{print $2}')
    echo "  status: ${STATUS:-?}"
    case "$STATUS" in Accepted) break ;; Invalid|Rejected) xcrun notarytool log "$SUB" "${NOTARY[@]}"; exit 1 ;; esac
    sleep 20
  done
  [ "$STATUS" = Accepted ] || { echo "notarization did not finish"; exit 1; }
  xcrun stapler staple "$DIST/Checklist.dmg"
  spctl --assess --type open --context context:primary-signature -v "$DIST/Checklist.dmg" || true
else
  echo "==> skipping notarization (no API key in $SIGNING_ENV and no '$PROFILE' keychain profile)"
fi
ls -lh "$DIST/Checklist.dmg"
