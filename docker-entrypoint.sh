#!/bin/sh
set -eu
case "$(uname -m)" in
  aarch64|arm64) sdk_arch=aarch64 ;;
  x86_64|amd64) sdk_arch=64 ;;
  *) echo "Unsupported CPU: $(uname -m)" >&2; exit 1 ;;
esac
export MVCAM_COMMON_RUNENV="${MVCAM_COMMON_RUNENV:-/opt/MVS/lib}"
sdk_dir="$MVCAM_COMMON_RUNENV/$sdk_arch"
if [ ! -f "$sdk_dir/libMvCameraControl.so" ]; then
  echo "Missing camera SDK: $sdk_dir/libMvCameraControl.so" >&2
  exit 1
fi
export LD_LIBRARY_PATH="$sdk_dir:$sdk_dir/ThirdParty${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ "${1:-}" = /bin/bash ] && [ -t 0 ]; then
  printf '\n编辑比赛参数: vim config.py\n启动检测程序: python Detect_linux.py\n停止检测程序: Ctrl+C（返回当前终端，可继续编辑）\n\n'
fi
exec "$@"
