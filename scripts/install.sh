#!/bin/bash
# Build, then install Wind.app into ~/Library/Input Methods and register it with Launch Services.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

bash scripts/build.sh

INSTALL_DIR="$HOME/Library/Input Methods"
TARGET="$INSTALL_DIR/Wind.app"
SOURCE="$ROOT/build/Wind.app"
LEGACY="$INSTALL_DIR/PinyinInput.app"

echo "==> Installing to $TARGET"
mkdir -p "$INSTALL_DIR"
rm -rf "$TARGET"
cp -R "$SOURCE" "$TARGET"
# Remove the bundle from before the rename (same input-source identifier).
if [ -d "$LEGACY" ]; then
    rm -rf "$LEGACY"
fi

# Stop any previous instance so the system launches the newly installed copy when selected.
# SIGKILL on purpose: imklaunchagent counts ordinary exits (including SIGTERM) as "abnormal deaths"
# and stops launching the input method after enough of them.
pkill -9 -x PinyinInput 2>/dev/null || true
pkill -9 -x Wind 2>/dev/null || true

# Register the bundle with Launch Services (without launching the long-running input method:
# a resident hand-started process gets in the way of imklaunchagent starting the real session).
LSR="/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/LaunchServices.framework/Versions/A/Support/lsregister"
[ -x "$LSR" ] && "$LSR" -f "$TARGET" >/dev/null 2>&1 || true

# Ask the app itself to register with the Carbon Text Input Source registry, then confirm
# from a fresh process that the registry actually lists it (the first query can be stale).
BUNDLE_ID="local.pinyininput.inputmethod.PinyinInput"
"$TARGET/Contents/MacOS/Wind" --register-input-source || true
sleep 1
if swift "$ROOT/Tools/register_input_source.swift" "$TARGET" "$BUNDLE_ID"; then
    echo "输入源已登记到系统。"
else
    echo "警告：系统注册表暂未列出 $BUNDLE_ID（可能仍在缓存刷新中，稍后再试；或需要注销重新登录一次）。" >&2
fi

# The Keyboard settings pane reads its input source list once into its own cache when it starts.
# Clear that cache and stop the extension so the "+" list is rebuilt from the current registry.
SETTINGS_CACHE="$(getconf DARWIN_USER_CACHE_DIR 2>/dev/null)com.apple.Keyboard-Settings.extension"
pkill -f "KeyboardSettings.appex" 2>/dev/null || true
if [ -n "$SETTINGS_CACHE" ] && [ -d "$SETTINGS_CACHE" ]; then
    rm -f "$SETTINGS_CACHE/com.apple.IntlDataCache.le" "$SETTINGS_CACHE/com.apple.IntlDataCache.le.kbdx"
fi
osascript -e 'tell application "System Settings" to quit' >/dev/null 2>&1 || true

cat <<'EOF'

安装完成！请按以下步骤启用 Wind：

  1. 打开 系统设置 → 键盘 → 输入法 → 编辑…
  2. 点击左下角 ＋，选择 简体中文 → Wind → 添加
  3. 用 Ctrl+Space（或菜单栏的输入法菜单）切换到 Wind

正在打开“键盘”设置面板…
EOF

sleep 1
open "x-apple.systempreferences:com.apple.Keyboard-Settings.extension" || true
