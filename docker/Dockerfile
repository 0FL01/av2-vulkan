# syntax=docker/dockerfile:1
# Converts video files to AV2 on a Vulkan device. Build it from the root of the repository:
#   docker build -f docker/Dockerfile -t 0fl01/av2-vulkan-encode .

FROM fedora:45 AS ffmpeg
RUN dnf -q -y --setopt=install_weak_deps=0 install \
    bzip2-devel diffutils gcc make nasm patch xz zlib-ng-compat-devel && dnf -q clean all
ARG FFMPEG=9.1
ARG FFMPEG_SHA256=1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433
WORKDIR /src
RUN curl -fsSL -o ffmpeg.tar.xz https://ffmpeg.org/releases/ffmpeg-$FFMPEG.tar.xz \
    && echo "$FFMPEG_SHA256  ffmpeg.tar.xz" | sha256sum -c \
    && tar xJf ffmpeg.tar.xz --strip 1
COPY docker/ffmpeg-av2.patch .
# Only what is part of FFmpeg, under the LGPL: it decodes the source and writes the container.
RUN patch -p1 < ffmpeg-av2.patch \
    && ./configure --prefix=/out --disable-autodetect --enable-zlib --enable-bzlib \
        --disable-debug --disable-doc --disable-ffplay --disable-network --disable-hwaccels \
        --disable-indevs --disable-outdevs \
    && make -s -j"$(nproc)" && make -s install \
    && mkdir /out/licenses && cp COPYING.LGPLv2.1 LICENSE.md ffmpeg-av2.patch /out/licenses

FROM fedora:45 AS av2
RUN dnf -q -y --setopt=install_weak_deps=0 install cargo gcc rust && dnf -q clean all
WORKDIR /src
COPY . .
# The checked-in SPIR-V is used, as there is no compiler for shaders here.
RUN --mount=type=cache,target=/root/.cargo/registry --mount=type=cache,target=/src/target \
    cargo build --release --locked -p av2-convert -p av2-gpu --bin av2conv --bin av2dec-gpu \
    && mkdir -p /out/bin /out/licenses \
    && install -s target/release/av2conv target/release/av2dec-gpu /out/bin \
    && cp LICENSE PATENTS /out/licenses

FROM registry.fedoraproject.org/fedora-minimal:45
RUN dnf -q -y --setopt=install_weak_deps=0 install \
    bzip2-libs mesa-vulkan-drivers vulkan-loader zlib-ng-compat && dnf -q clean all
COPY --from=ffmpeg /out/bin/ /usr/local/bin/
COPY --from=ffmpeg /out/licenses/ /usr/share/licenses/ffmpeg/
COPY --from=av2 /out/bin/ /usr/local/bin/
COPY --from=av2 /out/licenses/ /usr/share/licenses/av2-vulkan/
LABEL org.opencontainers.image.source=https://github.com/0FL01/av2-vulkan \
    org.opencontainers.image.description="Converts video files to AV2 on a Vulkan device" \
    org.opencontainers.image.licenses="BSD-2-Clause AND LGPL-2.1-or-later"
# The driver keeps its compiled shaders here. Mount a directory to keep them for the next run.
ENV MESA_SHADER_CACHE_DIR=/tmp/shaders
ENTRYPOINT ["av2conv"]
