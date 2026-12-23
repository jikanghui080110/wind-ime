#!/bin/bash
# Remove Wind.app (and the legacy PinyinInput.app) from ~/Library/Input Methods and delete the user model.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

APP="$HOME/Library/Input Methods/Wind.app"
LEGACY="$HOME/Library/Input Methods/PinyinInput.app"
SUPPORT="$HOME/Library/Application Support/PinyinInput"

pkill -9 -x Wind 2>/dev/null || true
pkill -9 -x PinyinInput 2>/dev/null || true

if [ -d "$LEGACY" ]; then
    rm -rf "$LEGACY"
    echo "已移除旧版应用：$LEGACY"
fi

if [ -d "$APP" ]; then
    rm -rf "$APP"
    echo "已移除应用：$APP"
else
    echo "未找到已安装的应用（无需移除）：$APP"
fi

if [ -d "$SUPPORT" ]; then
    rm -rf "$SUPPORT"
    echo "已移除用户词频数据：$SUPPORT"
else
    echo "未找到用户词频数据（无需移除）：$SUPPORT"
fi

echo "卸载完成。如果 系统设置 → 键盘 → 输入法 列表中仍显示 Wind，选中后点“−”即可移除。"
