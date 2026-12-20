#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Packaging builds with Xcode's clang (below), while plain cargo builds use the
# default cc. Sharing a target dir makes CMake-based crates see a compiler
# change, wipe their cache and lose the install prefix, so keep them apart.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PROJECT_DIR/target/package}"
TARGET_DIR="$CARGO_TARGET_DIR"
PACKAGE_MODE="${1:-install}"
if [[ "$PACKAGE_MODE" != install && "$PACKAGE_MODE" != --dmg ]]; then
  echo "Usage: $0 [--dmg]" >&2
  exit 1
fi
VERSION="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$PROJECT_DIR/Cargo.toml" | head -n 1)"
# Keep native dependencies on the same Xcode SDK and deployment target as the app.
export SDKROOT="${SDKROOT:-$(xcrun --sdk macosx --show-sdk-path)}"
export CC="${CC:-$(xcrun --find clang)}"
export CXX="${CXX:-$(xcrun --find clang++)}"
export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="${CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER:-$CC}"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.0}"
DIST_DIR="$PROJECT_DIR/dist"
APP_DIR="$DIST_DIR/Pyzhscriber.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
INSTALL_APP="/Applications/Pyzhscriber.app"
INSTALL_STAGING="/Applications/.Pyzhscriber.installing.app"
INSTALL_BACKUP="/Applications/.Pyzhscriber.previous.app"

# Metal's Objective-C availability checks need Clang's runtime, which Rust's
# -nodefaultlibs link does not include automatically.
CLANG_RUNTIME="$("$CC" --print-file-name=libclang_rt.osx.a)"
cargo rustc --locked --release --bin pyzhscriber --manifest-path "$PROJECT_DIR/Cargo.toml" \
  -- -C "link-arg=$CLANG_RUNTIME"

if [[ "$APP_DIR" != "$PROJECT_DIR"/dist/Pyzhscriber.app ]]; then
  echo "Unexpected bundle path: $APP_DIR" >&2
  exit 1
fi
rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"
cp "$TARGET_DIR/release/pyzhscriber" "$MACOS_DIR/Pyzhscriber"
cp -R "$PROJECT_DIR/resources/." "$RESOURCES_DIR/"

# Shipping compiled ggml kernels avoids compiling ~35 Metal sources at launch,
# which takes seconds and keeps the per-kernel libraries resident. As in ggml's
# non-embedded CMake build, default.metallib holds every kernel and
# ggml-tensor.metallib the Metal 4 tensor API variants that M5 GPUs use. That
# build leaves out conv.metal's tensor conv_2d, which ggml selects on M5, so it
# is added here. The vendored loader falls back to the embedded sources if
# either library fails to load.
GGML_SRC="$PROJECT_DIR/vendor/transcribe-cpp-sys/ggml/src"
METAL_KERNELS="$GGML_SRC/ggml-metal/kernels"
METAL_AIR_DIR="$DIST_DIR/metal-air"
rm -rf "$METAL_AIR_DIR"
mkdir -p "$METAL_AIR_DIR"
METAL_FLAGS=(-O3 -DGGML_METAL_HAS_BF16 -I "$GGML_SRC" -I "$GGML_SRC/ggml-metal")
METAL_SOURCES=()
while IFS= read -r source; do
  METAL_SOURCES+=("$source")
done < <(sed -n '/^set(METALLIB_KERNEL_SOURCES/,/^)/s#.*kernels/\([a-z0-9_]*\)\.metal.*#\1#p' \
  "$GGML_SRC/ggml-metal/CMakeLists.txt")
if (( ${#METAL_SOURCES[@]} == 0 )); then
  echo "ggml Metal kernel list not found." >&2
  exit 1
fi
for source in "${METAL_SOURCES[@]}"; do
  xcrun -sdk macosx metal "${METAL_FLAGS[@]}" \
    -c "$METAL_KERNELS/$source.metal" -o "$METAL_AIR_DIR/$source.air" &
done
for source in mul_mm_tensor fa_tensor conv; do
  xcrun -sdk macosx metal "${METAL_FLAGS[@]}" -mtargetos=macos26.0 -DGGML_METAL_HAS_TENSOR \
    -c "$METAL_KERNELS/$source.metal" -o "$METAL_AIR_DIR/${source}_tensor.air" &
done
for job in $(jobs -p); do
  wait "$job"
done
air_files=()
for source in "${METAL_SOURCES[@]}"; do
  air_files+=("$METAL_AIR_DIR/$source.air")
done
xcrun -sdk macosx metallib "${air_files[@]}" -o "$RESOURCES_DIR/default.metallib"
xcrun -sdk macosx metallib "$METAL_AIR_DIR/mul_mm_tensor_tensor.air" "$METAL_AIR_DIR/fa_tensor_tensor.air" \
  "$METAL_AIR_DIR/conv_tensor.air" \
  -o "$RESOURCES_DIR/ggml-tensor.metallib"
rm -rf "$METAL_AIR_DIR"

ICONSET_DIR="$DIST_DIR/Pyzhscriber.iconset"
rm -rf "$ICONSET_DIR"
mkdir -p "$ICONSET_DIR"
for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$PROJECT_DIR/assets/app-icon.png" \
    --out "$ICONSET_DIR/icon_${size}x${size}.png" >/dev/null
  retina_size=$((size * 2))
  sips -z "$retina_size" "$retina_size" "$PROJECT_DIR/assets/app-icon.png" \
    --out "$ICONSET_DIR/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET_DIR" -o "$RESOURCES_DIR/Pyzhscriber.icns"
rm -rf "$ICONSET_DIR"

cat > "$CONTENTS_DIR/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleDisplayName</key><string>Pyzhscriber</string>
  <key>CFBundleExecutable</key><string>Pyzhscriber</string>
  <key>CFBundleIconFile</key><string>Pyzhscriber</string>
  <key>CFBundleIdentifier</key><string>com.yolki.pyzhscriber</string>
  <key>CFBundleName</key><string>Pyzhscriber</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>$MACOSX_DEPLOYMENT_TARGET</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>Pyzhscriber records speech only while the transcription shortcut is held.</string>
  <key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST

SIGN_IDENTITY="${PYZHSCRIBER_SIGN_IDENTITY:-}"
if [[ -z "$SIGN_IDENTITY" ]]; then
  SIGN_IDENTITY="$(security find-identity -v -p codesigning | sed -n 's/.*"\(Apple Development:[^"]*\)".*/\1/p' | head -n 1)"
fi
if [[ -z "$SIGN_IDENTITY" ]]; then
  echo "No Apple Development signing identity found." >&2
  exit 1
fi

codesign --force --deep --options runtime --timestamp=none \
  --entitlements "$PROJECT_DIR/resources/Pyzhscriber.entitlements" \
  --sign "$SIGN_IDENTITY" "$APP_DIR"
codesign --verify --deep --strict --verbose=2 "$APP_DIR"

if [[ "$PACKAGE_MODE" == --dmg ]]; then
  DMG_STAGE="$(mktemp -d "$DIST_DIR/dmg-stage.XXXXXX")"
  trap 'rm -rf "$DMG_STAGE"' EXIT
  ditto "$APP_DIR" "$DMG_STAGE/Pyzhscriber.app"
  ln -s /Applications "$DMG_STAGE/Applications"
  DMG_NAME="Pyzhscriber-$VERSION-$(uname -m).dmg"
  hdiutil create -volname "Pyzhscriber $VERSION" -srcfolder "$DMG_STAGE" \
    -format UDZO -ov "$DIST_DIR/$DMG_NAME"
  (cd "$DIST_DIR" && shasum -a 256 "$DMG_NAME" > "$DMG_NAME.sha256")
  echo "$DIST_DIR/$DMG_NAME"
  exit 0
fi

if [[ "$INSTALL_APP" != "/Applications/Pyzhscriber.app" ]] ||
   [[ "$INSTALL_STAGING" != "/Applications/.Pyzhscriber.installing.app" ]] ||
   [[ "$INSTALL_BACKUP" != "/Applications/.Pyzhscriber.previous.app" ]]; then
  echo "Unexpected installation path." >&2
  exit 1
fi

rm -rf "$INSTALL_STAGING" "$INSTALL_BACKUP"
ditto "$APP_DIR" "$INSTALL_STAGING"
codesign --verify --deep --strict --verbose=2 "$INSTALL_STAGING"

# Swapping the bundle underneath a running instance leaves it with a deleted
# executable, which makes TCC reject it and the microphone go silent.
WAS_RUNNING=0
if pgrep -xq Pyzhscriber; then
  WAS_RUNNING=1
  pkill -x Pyzhscriber || true
  for _ in $(seq 1 50); do
    pgrep -xq Pyzhscriber || break
    sleep 0.1
  done
fi

if [[ -e "$INSTALL_APP" ]]; then
  mv "$INSTALL_APP" "$INSTALL_BACKUP"
fi
if ! mv "$INSTALL_STAGING" "$INSTALL_APP"; then
  if [[ -e "$INSTALL_BACKUP" ]]; then
    mv "$INSTALL_BACKUP" "$INSTALL_APP"
  fi
  exit 1
fi
if ! codesign --verify --deep --strict --verbose=2 "$INSTALL_APP"; then
  rm -rf "$INSTALL_APP"
  if [[ -e "$INSTALL_BACKUP" ]]; then
    mv "$INSTALL_BACKUP" "$INSTALL_APP"
  fi
  exit 1
fi
rm -rf "$INSTALL_BACKUP"

if [[ "$WAS_RUNNING" == 1 ]]; then
  # LaunchServices can briefly return error -600 right after the bundle is
  # replaced, so retry the background relaunch a few times before giving up.
  for _ in 1 2 3 4 5; do
    if open -g -a "$INSTALL_APP" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done
fi

echo "$INSTALL_APP"
