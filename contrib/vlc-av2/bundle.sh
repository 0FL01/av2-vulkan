#!/usr/bin/env bash
# Package the standalone module for the extension point in Flathub VLC 3.
set -euo pipefail
cd "$(dirname "$0")/../.."
contrib/vlc-av2/build.sh --flatpak
out=${CARGO_TARGET_DIR:-target}/vlc
id=org.videolan.VLC.Plugin.av2
arch=$(flatpak --default-arch)
branch=$(flatpak info --show-metadata org.videolan.VLC | sed -n '/^\[Extension org.videolan.VLC.Plugin\]$/,/^\[/s/^versions=\([^;]*\).*/\1/p')
[[ $branch == 3-* ]]
work=$(mktemp -d "$out/package.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/build/files/plugins"
cp "$out/plugins/libav2_plugin.so" "$work/build/files/plugins/"
cat > "$work/build/metadata" <<END
[Runtime]
name=$id
runtime=$(flatpak info --show-runtime org.videolan.VLC)
sdk=$(flatpak info --show-sdk org.videolan.VLC)

[ExtensionOf]
ref=app/org.videolan.VLC/$arch/stable
END
flatpak build-export --runtime --files=files "$work/repo" "$work/build" "$branch"
flatpak build-bundle --runtime "$work/repo" "$out/$id.flatpak" "$id" "$branch"
