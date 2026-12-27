#!/bin/bash
# Stage and verify the bundle on the destination volume. An ordinary update
# leaves input-source preferences, other processes and system caches alone.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --register ) ]]; then
    echo 'usage: bash scripts/install.sh [--register]' >&2
    exit 2
fi
INSTALL_DIR="$HOME/Library/Input Methods"
TARGET="$INSTALL_DIR/Wind.app"
SOURCE="$ROOT/build/Wind.app"
[[ ! -L "$TARGET" ]] || { echo 'Refusing symlink at Wind.app' >&2; exit 1; }
if [[ -e "$TARGET" ]]; then
    [[ -d "$TARGET" && "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$TARGET/Contents/Info.plist")" == local.pinyininput.inputmethod.PinyinInput ]] || { echo 'Unexpected app at installation path' >&2; exit 1; }
fi
swift build -c release --product pinyin-cli
bash scripts/build.sh
mkdir -p "$INSTALL_DIR"
STAGE="$(mktemp -d "$INSTALL_DIR/.wind-update.XXXXXXXX")"
NEXT="$STAGE/Wind.app"
PREVIOUS="$STAGE/previous"
finished=0
cleanup() {
    local rc=$?
    trap - EXIT INT TERM HUP
    if [[ $finished == 0 ]]; then
        if [[ -d "$PREVIOUS" ]]; then
            if [[ -e "$TARGET" ]]; then
                mv "$TARGET" "$STAGE/failed" || { echo "Backup kept at $PREVIOUS" >&2; exit 1; }
            fi
            mv "$PREVIOUS" "$TARGET" || { echo "Backup kept at $PREVIOUS" >&2; exit 1; }
            echo 'Restored the previous Wind bundle.' >&2
        elif [[ ${fresh:-0} == 1 && ! -e "$NEXT" && -d "$TARGET" ]]; then
            mv "$TARGET" "$STAGE/failed" || exit 1
        fi
    fi
    rm -rf "$STAGE"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
verify() {
    codesign --verify --deep --strict "$1"
    cmp "$SOURCE/Contents/MacOS/Wind" "$1/Contents/MacOS/Wind"
    cmp Resources/dict.bin "$1/Contents/Resources/dict.bin"
    cmp Resources/wind.pdf "$1/Contents/Resources/wind.pdf"
}
ditto --noextattr --norsrc "$SOURCE" "$NEXT"
verify "$NEXT"
PINYIN_USER_MODEL_PATH="$STAGE/test.json" .build/release/pinyin-cli --dict "$NEXT/Contents/Resources/dict.bin" --selftest
fresh=0
if [[ -d "$TARGET" ]]; then
    mv "$TARGET" "$PREVIOUS"
else
    fresh=1
fi
mv "$NEXT" "$TARGET"
verify "$TARGET"
if [[ $fresh == 1 || ${1:-} == --register ]]; then
    "$TARGET/Contents/MacOS/Wind" --register-input-source
fi
finished=1
# Stop only the previous executable at this user's exact installation path.
# An old process may still map the renamed file under the backup path.
while read -r pid executable; do
    if [[ "$executable" == "$TARGET/Contents/MacOS/Wind" || "$executable" == "$PREVIOUS/Contents/MacOS/Wind" ]]; then
        kill -TERM "$pid" 2>/dev/null || echo 'Wind was already exiting.' >&2
    fi
done < <(ps -axo pid=,comm=)
echo "Installed and verified: $TARGET"
