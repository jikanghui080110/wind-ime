#!/bin/bash
# Automated InputMethodKit compatibility scenarios against the installed Wind.app.
# Uses AppKit NSTextView/NSTextField and WKWebView contenteditable/textarea inside a small
# in-process host (keys are synthesized as CGEvent-backed NSEvents and routed through the
# normal NSTextInputContext -> IMK server path). The IMK server runs with an isolated
# PINYIN_USER_MODEL_PATH profile, so the user's real user.json is left untouched.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

APP="$HOME/Library/Input Methods/Wind.app"
if [ ! -d "$APP" ]; then
    echo "Wind.app is not installed; run bash scripts/install.sh first." >&2
    exit 2
fi

echo "==> Building compatibility host"
swiftc -O Tools/compat_host.swift -framework Cocoa -framework WebKit -framework Carbon \
    -o "$ROOT/.build/WindCompatHost"

# Stop any previously running instance so imklaunchagent starts Wind with the test profile.
for pid in $(pgrep -x Wind || true); do
    kill "$pid" 2>/dev/null || true
done
PROFILE="$(mktemp -u "${TMPDIR:-/tmp}/wind-compat-user.XXXXXX.json")"
launchctl setenv PINYIN_USER_MODEL_PATH "$PROFILE"

cleanup() {
    launchctl unsetenv PINYIN_USER_MODEL_PATH 2>/dev/null || true
    for pid in $(pgrep -x Wind || true); do
        kill "$pid" 2>/dev/null || true
    done
    rm -f "$PROFILE"
}
trap cleanup EXIT

echo "==> Running AppKit / WebKit compatibility scenarios (isolated user profile)"
"$ROOT/.build/WindCompatHost"
