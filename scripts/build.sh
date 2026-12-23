#!/bin/bash
# Build Wind (Swift target: PinyinInput) and assemble build/Wind.app.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VENDOR_DICT="vendor/rime-pinyin-simp/pinyin_simp.dict.yaml"
DICT_BIN="Resources/dict.bin"
APP="build/Wind.app"
CONTENTS="$APP/Contents"

echo "==> Checking dictionary source"
if [ ! -f "$VENDOR_DICT" ]; then
    python3 Tools/fetch_dict.py
fi

echo "==> Checking compiled dictionary"
if [ ! -f "$DICT_BIN" ] || [ "$VENDOR_DICT" -nt "$DICT_BIN" ] \
   || [ Resources/extra_words.tsv -nt "$DICT_BIN" ] \
   || [ Resources/corpus_freq.tsv -nt "$DICT_BIN" ] \
   || [ Resources/custom_words.tsv -nt "$DICT_BIN" ] \
   || [ Resources/names_phrases.tsv -nt "$DICT_BIN" ]; then
    python3 Tools/build_dict.py
fi

echo "==> Checking POS lexicon"
if [ ! -f Resources/pos.bin ] || [ "$DICT_BIN" -nt Resources/pos.bin ]; then
    python3 Tools/build_pos.py
fi

echo "==> Building PinyinInput (release)"
swift build -c release --product PinyinInput

BIN_DIR="$(swift build -c release --show-bin-path)"
BIN="$BIN_DIR/PinyinInput"
if [ ! -x "$BIN" ]; then
    echo "error: built binary not found at $BIN" >&2
    exit 1
fi

echo "==> Assembling $APP"
rm -rf build/PinyinInput.app
rm -rf "$APP"
mkdir -p "$CONTENTS/MacOS" "$CONTENTS/Resources"
cp "$BIN" "$CONTENTS/MacOS/Wind"
chmod +x "$CONTENTS/MacOS/Wind"
cp Resources/Info.plist "$CONTENTS/Info.plist"
printf 'APPL????' > "$CONTENTS/PkgInfo"
cp "$DICT_BIN" "$CONTENTS/Resources/dict.bin"
if [ -f Resources/lm.bin ]; then
    cp Resources/lm.bin "$CONTENTS/Resources/lm.bin"
fi
if [ -f Resources/word_lm.bin ]; then
    cp Resources/word_lm.bin "$CONTENTS/Resources/word_lm.bin"
fi
if [ -f Resources/tri_lm.bin ]; then
    cp Resources/tri_lm.bin "$CONTENTS/Resources/tri_lm.bin"
fi
if [ -f Resources/pos.bin ]; then
    cp Resources/pos.bin "$CONTENTS/Resources/pos.bin"
fi
for model in word_tri_lm.bin tag_lm.bin emb.bin masked_lm.bin assoc_lm.bin; do
    if [ -f "Resources/$model" ]; then
        cp "Resources/$model" "$CONTENTS/Resources/$model"
    fi
done
if [ -f vendor/lm-corpus/README.md ]; then
    cp vendor/lm-corpus/README.md "$CONTENTS/Resources/LICENSE-lm-corpus.txt"
fi
if [ -f vendor/lm-corpus/lccc/NOTICE.md ]; then
    cp vendor/lm-corpus/lccc/NOTICE.md "$CONTENTS/Resources/LICENSE-lccc.txt"
fi
if [ -f vendor/extra-words/jieba/LICENSE ]; then
    cp vendor/extra-words/jieba/LICENSE "$CONTENTS/Resources/LICENSE-jieba.txt"
fi
if [ -f vendor/extra-words/cc-cedict/LICENSE-CC-BY-SA-4.0.txt ]; then
    cp vendor/extra-words/cc-cedict/LICENSE-CC-BY-SA-4.0.txt "$CONTENTS/Resources/LICENSE-CC-BY-SA-4.0.txt"
fi
if [ -f vendor/extra-words/SOURCES.json ]; then
    cp vendor/extra-words/SOURCES.json "$CONTENTS/Resources/extra-words-sources.json"
fi
if [ -f Resources/AppIcon.icns ]; then
    cp Resources/AppIcon.icns "$CONTENTS/Resources/AppIcon.icns"
fi
for lproj in Resources/*.lproj; do
    if [ -d "$lproj" ]; then
        cp -R "$lproj" "$CONTENTS/Resources/"
    fi
done
for icon in Resources/wind.pdf Resources/wind.tiff; do
    if [ -f "$icon" ]; then
        cp "$icon" "$CONTENTS/Resources/"
    fi
done
if [ -f vendor/rime-pinyin-simp/LICENSE ]; then
    cp vendor/rime-pinyin-simp/LICENSE "$CONTENTS/Resources/LICENSE-rime-pinyin-simp.txt"
else
    echo "warning: vendor/rime-pinyin-simp/LICENSE not found; skipping license copy" >&2
fi

echo "==> Validating Info.plist"
plutil -lint "$CONTENTS/Info.plist"

SIGN_ID="${PINYIN_SIGN_IDENTITY:-PinyinInput Local Code Signing}"
if security find-identity -v -p codesigning 2>/dev/null | grep -qF "$SIGN_ID"; then
    echo "==> Signing with '$SIGN_ID'"
    codesign --force --options runtime --sign "$SIGN_ID" --keychain "$HOME/Library/Keychains/login.keychain-db" --timestamp=none "$APP"
else
    echo "==> Signing (ad-hoc; macOS may drop an ad-hoc signed input method from the input source registry)" >&2
    codesign --force --sign - --timestamp=none "$APP"
fi
codesign --verify --strict --verbose=2 "$APP"

echo "==> Bundle info"
file "$CONTENTS/MacOS/Wind"
echo "archs: $(lipo -archs "$CONTENTS/MacOS/Wind")"
ls -l "$CONTENTS" "$CONTENTS/MacOS" "$CONTENTS/Resources"

echo "BUILD SUCCEEDED: $ROOT/$APP"
