# Build image for the radiance CI job (.github/workflows/radiance-build.yml): everything the pinned radiance, libr3d-bc,
# moe-remote builds need, preinstalled so a run does not apt-get on every start.
#
# Slim on purpose: the builds use only the HIP compiler (rocm-llvm via hipcc), the HIP runtime (amdhip64, found by
# find_library) and the header-only rocWMMA -- no ROCm math libraries -- so this takes the rocm-hip-runtime-dev
# meta-package instead of the full rocm/dev image. The tag is a hash of this file (radiance-build-image.yml).
FROM ubuntu:24.04

ARG ROCM_VERSION=7.2.4

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl gnupg; \
    mkdir -p /etc/apt/keyrings; \
    curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor -o /etc/apt/keyrings/rocm.gpg; \
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/${ROCM_VERSION} noble main" \
        > /etc/apt/sources.list.d/rocm.list; \
    printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' > /etc/apt/preferences.d/rocm-pin-600; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        rocm-hip-runtime-dev rocwmma-dev \
        git cmake python3 python3-pip g++-14 gcc-14 ccache zlib1g-dev \
        pkg-config libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev; \
    apt-get purge -y --auto-remove curl gnupg; \
    python3 -m pip install --no-cache-dir --break-system-packages 'ninja>=1.13,<2' 'pyyaml==6.0.3'; \
    test "$(printf '%s\n1.13.0\n' "$(ninja --version)" | sort -V | head -1)" = 1.13.0; \
    rm -rf /var/lib/apt/lists/*; \
    test -x /opt/rocm-${ROCM_VERSION}/lib/llvm/bin/clang++; \
    test -e /opt/rocm-${ROCM_VERSION}/lib/libamdhip64.so

# ninja is the PyPI build (>= 1.13), not Ubuntu's: the component build driver (tools/bigcherry/campaign/component_scheduler.py) shares one GNU jobserver
# between the concurrently building components and needs a ninja that joins it; the apt package is older and the driver then builds serially.

# The SDK is the versioned install, never the /opt/rocm symlink: the build names it through the recipe stack
# (tools/tests/build/test_rocm_sdk_explicit.py checks this ARG against that stack and the example host).
ENV ROCM_PATH=/opt/rocm-${ROCM_VERSION}
