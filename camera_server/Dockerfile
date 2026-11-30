# Stage 1: build librealsense (pinned release, SHA-256 checked) with the RSUSB backend
# and Python bindings. Stage 2: minimal runtime with the SDK, Python 3 and Pillow.
FROM ubuntu:24.04 AS builder
ARG LIBRS_VERSION=2.59.1
ARG LIBRS_SHA256=8de92d31412c272b62fc14b830bb17e5c16d6adda6d1c156009ebdfb4aa02f20
ARG BUILD_JOBS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git curl ca-certificates pkg-config \
    libusb-1.0-0-dev libudev-dev libssl-dev python3-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN curl -fL --retry 3 "https://codeload.github.com/realsenseai/librealsense/tar.gz/refs/tags/v${LIBRS_VERSION}" -o sdk.tar.gz \
    && echo "${LIBRS_SHA256}  sdk.tar.gz" | sha256sum -c - \
    && mkdir sdk && tar -xzf sdk.tar.gz --strip-components=1 -C sdk
RUN cmake -S sdk -B build \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/realsense \
      -DCMAKE_INSTALL_LIBDIR=lib -DPYTHON_INSTALL_DIR=/opt/realsense/python \
      -DPYTHON_EXECUTABLE=/usr/bin/python3 \
      -DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON \
      -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_TOOLS=OFF \
      -DBUILD_GLSL_EXTENSIONS=OFF -DBUILD_WITH_DDS=OFF -DBUILD_ROSBAG2=OFF \
      -DCHECK_FOR_UPDATES=OFF -DENABLE_AI_ASSISTANT=OFF -DENABLE_STATS=OFF \
    && cmake --build build --parallel "${BUILD_JOBS}" \
    && cmake --install build \
    && mkdir -p /opt/realsense/share \
    && cp sdk/config/99-realsense-libusb.rules sdk/LICENSE /opt/realsense/share/

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pil libusb-1.0-0 libudev1 libssl3t64 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/realsense /opt/realsense
ENV PYTHONPATH=/opt/realsense/python \
    LD_LIBRARY_PATH=/opt/realsense/lib \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY camera_server.py diagnose.py /app/
# Build-time check: Python bindings and runtime libraries must load, even without USB.
RUN python3 -c "import pyrealsense2; from PIL import Image"
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)" || exit 1
CMD ["python3", "camera_server.py"]
