#!/bin/zsh
set -e
cd "$(dirname "$0")"
swift build -c release
APP="$HOME/Desktop/RyuMetal.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/RyuMetal "$APP/Contents/MacOS/RyuMetal"
# icon
if [ -f icon.png ]; then
  ICONSET=$(mktemp -d)/AppIcon.iconset; mkdir -p "$ICONSET"
  for s in 16 32 64 128 256 512 1024; do sips -z $s $s icon.png --out "$ICONSET/icon_${s}x${s}.png" >/dev/null; done
  iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"
fi
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>RyuMetal</string>
<key>CFBundleDisplayName</key><string>RyuMetal</string>
<key>CFBundleIdentifier</key><string>local.ryumetal</string>
<key>CFBundleVersion</key><string>1.0</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleExecutable</key><string>RyuMetal</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>CFBundleDocumentTypes</key><array><dict>
<key>CFBundleTypeName</key><string>Video</string>
<key>CFBundleTypeRole</key><string>Viewer</string>
<key>LSHandlerRank</key><string>Alternate</string>
<key>LSItemContentTypes</key><array>
<string>public.movie</string><string>public.video</string>
<string>org.matroska.mkv</string><string>public.image</string>
</array></dict></array>
</dict></plist>
PLIST
# Strip quarantine/Finder xattrs (synced sources can carry
# them into bundle contents): codesign rejects detritus.
xattr -cr "$APP"
codesign --force --sign - "$APP"
echo "Built $APP"
