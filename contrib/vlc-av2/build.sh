#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ${1:-} == --flatpak ]]; then
    prefix=$(flatpak info --show-location org.videolan.VLC)/files
    export PKG_CONFIG_PATH="$prefix/lib/pkgconfig"
    pc=(pkg-config --define-variable=prefix="$prefix")
else
    pc=(pkg-config)
fi
"${pc[@]}" --atleast-version=3 --max-version=3.99 vlc-plugin
out=${CARGO_TARGET_DIR:-target}/vlc
cargo build --release --target-dir "$out" -p av2-ffi --no-default-features --features vlc,gpu
mkdir -p "$out/plugins"
"${CC:-cc}" -std=gnu11 -O2 -Wall -Wextra -Werror -fPIC -shared -DMODULE_STRING='"av2"' \
    $("${pc[@]}" --cflags vlc-plugin) -Icrates/av2-ffi/include contrib/vlc-av2/{av2,demux,matroska}.c \
    "$out/release/libav2.a" -Wl,--exclude-libs,ALL -Wl,-z,defs $("${pc[@]}" --libs vlc-plugin) \
    -lpthread -ldl -lm -s -o "$out/plugins/libav2_plugin.so"
