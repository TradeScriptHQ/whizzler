#!/bin/sh
# Packs one release archive: whizzler-$TAG-$TARGET.tar.gz with
#   bin/whizzler
#   backend/librustc_codegen_whizzler.{dylib,so}                       (stable 1.100.1 when STABLE_PLUGIN_DIR is set)
#   backend/<nightly-toolchain>/librustc_codegen_whizzler.{dylib,so}   (nightly, when STABLE_PLUGIN_DIR is set)
#   manifest.json    (version, channel, git sha, rustc toolchain(s), target)
#   README.md, LICENSE*, THIRD-PARTY-NOTICES (when present)
#
#   TAG=v0.1.0 CHANNEL=stable TARGET=aarch64-apple-darwin \
#   TARGET_DIR=target-release/release STABLE_PLUGIN_DIR=target-release-stable/release \
#   OUT_DIR=dist scripts/release/package.sh
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
: "${TAG:?TAG is required (v0.1.0, nightly)}"
: "${TARGET:?TARGET is required (aarch64-apple-darwin, ...)}"
CHANNEL=${CHANNEL:-stable}
TARGET_DIR=${TARGET_DIR:-$ROOT/target/release}
STABLE_PLUGIN_DIR=${STABLE_PLUGIN_DIR:-}
STABLE_TOOLCHAIN=${STABLE_TOOLCHAIN:-1.100.1}
OUT_DIR=${OUT_DIR:-$ROOT/dist}
GIT_SHA=${GIT_SHA:-$(git -C "$ROOT" rev-parse HEAD)}
case "$TARGET" in
    *-apple-darwin) PLUGIN=librustc_codegen_whizzler.dylib ;;
    *-linux-*) PLUGIN=librustc_codegen_whizzler.so ;;
    *) echo "package.sh: unsupported target $TARGET" >&2; exit 1 ;;
esac
NIGHTLY_TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
NAME="whizzler-$TAG-$TARGET"

for f in "$TARGET_DIR/whizzler" "$TARGET_DIR/$PLUGIN"; do
    [ -f "$f" ] || { echo "package.sh: missing $f (build with --release first)" >&2; exit 1; }
done
if [ -n "$STABLE_PLUGIN_DIR" ]; then
    [ -f "$STABLE_PLUGIN_DIR/$PLUGIN" ] || { echo "package.sh: missing $STABLE_PLUGIN_DIR/$PLUGIN (build stable plugin with --release first)" >&2; exit 1; }
fi

mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd)
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/whizzler-package.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$STAGE/bin" "$STAGE/backend"
cp "$TARGET_DIR/whizzler" "$STAGE/bin/whizzler"
chmod 755 "$STAGE/bin/whizzler"
if [ -n "$STABLE_PLUGIN_DIR" ]; then
    cp "$STABLE_PLUGIN_DIR/$PLUGIN" "$STAGE/backend/$PLUGIN"
    chmod 644 "$STAGE/backend/$PLUGIN"
    mkdir -p "$STAGE/backend/$NIGHTLY_TOOLCHAIN"
    cp "$TARGET_DIR/$PLUGIN" "$STAGE/backend/$NIGHTLY_TOOLCHAIN/$PLUGIN"
    chmod 644 "$STAGE/backend/$NIGHTLY_TOOLCHAIN/$PLUGIN"
    PRIMARY_TOOLCHAIN=$STABLE_TOOLCHAIN
    TOOLCHAINS_JSON="[\"$STABLE_TOOLCHAIN\", \"$NIGHTLY_TOOLCHAIN\"]"
else
    cp "$TARGET_DIR/$PLUGIN" "$STAGE/backend/$PLUGIN"
    chmod 644 "$STAGE/backend/$PLUGIN"
    PRIMARY_TOOLCHAIN=$NIGHTLY_TOOLCHAIN
    TOOLCHAINS_JSON="[\"$NIGHTLY_TOOLCHAIN\"]"
fi
for f in "$ROOT"/README.md "$ROOT"/LICENSE* "$ROOT"/THIRD-PARTY-NOTICES; do
    [ -f "$f" ] && cp "$f" "$STAGE/"
done
cat > "$STAGE/manifest.json" <<JSON
{
  "name": "whizzler",
  "version": "$TAG",
  "channel": "$CHANNEL",
  "git_sha": "$GIT_SHA",
  "rustc_toolchain": "$PRIMARY_TOOLCHAIN",
  "rustc_toolchains": $TOOLCHAINS_JSON,
  "target": "$TARGET",
  "built_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

# Stable entry order and owner so the archive does not depend on the builder.
(cd "$STAGE" && find . -type f | LC_ALL=C sort > "$STAGE.list")
if tar --version 2>/dev/null | grep -q 'GNU tar'; then
    tar -C "$STAGE" --owner=0 --group=0 --numeric-owner -czf "$OUT_DIR/$NAME.tar.gz" -T "$STAGE.list"
else
    tar -C "$STAGE" --uid 0 --gid 0 -czf "$OUT_DIR/$NAME.tar.gz" -T "$STAGE.list"
fi
rm -f "$STAGE.list"
echo "$OUT_DIR/$NAME.tar.gz"
