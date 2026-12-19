# syntax=docker/dockerfile:1
# Python 3.12+ and Quadrants-based Genesis image. Dependencies are baked at
# build time from uv.lock; containers never run `uv sync` at startup.

ARG BASE_IMAGE=ubuntu:24.04
ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.11.26
ARG BUILD_TARGET=worker-cpu

FROM ${BASE_IMAGE}

ARG PYTHON_VERSION
ARG UV_VERSION
ARG BUILD_TARGET
ARG TORCH_BACKEND=""
ARG EXTRAS=""
ARG CHINA_MIRROR=official
ARG PYTORCH_INDEX_URL=""
ARG EDITABLE=0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    VIRTUAL_ENV=/workspace/.venv

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Bootstrap with distro Python, then use uv-managed Python for all targets so
# Ubuntu 22.04 CUDA bases also get a supported Python without deadsnakes.
RUN set -eux; \
    apt-get update; \
    TINFO_PKG="libtinfo6"; \
    if apt-cache show libtinfo5 >/dev/null 2>&1; then TINFO_PKG="libtinfo5"; fi; \
    apt-get install -y --no-install-recommends \
        bash build-essential ca-certificates cmake curl git \
        libegl1 libgl1 libosmesa6 libglu1-mesa libgomp1 \
        libopencv-dev ${TINFO_PKG} \
        python3 python3-venv python3-pip; \
    rm -rf /var/lib/apt/lists/*; \
    python3 -m venv /opt/uv-bootstrap; \
    /opt/uv-bootstrap/bin/pip install --no-cache-dir "uv==${UV_VERSION}"; \
    uv() { /opt/uv-bootstrap/bin/uv "$@"; }; \
    uv python install "${PYTHON_VERSION}"; \
    chmod -R a+rX /opt/uv-bootstrap /opt/uv-python

ENV PATH="/workspace/.venv/bin:/opt/uv-bootstrap/bin:${PATH}"

ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m ${USERNAME}

WORKDIR /workspace
COPY . /workspace

# One locked dependency sync (project installed non-editable by default), then
# torch/torchvision from a single explicit backend source at lock base versions.
# No post-sync pip overlay: `uv pip check` verifies the final environment.
RUN set -eux; \
    case "${BUILD_TARGET}" in \
        worker-cpu) DEFAULT_TORCH="cpu"; DEFAULT_EXTRAS="k8s,s3"; GENESIS_BACKEND_VALUE="cpu" ;; \
        worker-gpu|world-fit) DEFAULT_TORCH="cu128"; DEFAULT_EXTRAS="k8s,s3"; GENESIS_BACKEND_VALUE="cuda" ;; \
        world-build) DEFAULT_TORCH="cpu"; DEFAULT_EXTRAS="k8s,s3,fracture"; GENESIS_BACKEND_VALUE="cpu" ;; \
        edge) DEFAULT_TORCH="cpu"; DEFAULT_EXTRAS="deploy"; GENESIS_BACKEND_VALUE="cpu" ;; \
        worker-musa) DEFAULT_TORCH="musa"; DEFAULT_EXTRAS="k8s,s3"; GENESIS_BACKEND_VALUE="cpu" ;; \
        *) echo "unsupported BUILD_TARGET=${BUILD_TARGET}" >&2; exit 2 ;; \
    esac; \
    UV_TORCH_BACKEND="${TORCH_BACKEND:-${DEFAULT_TORCH}}"; \
    case "${UV_TORCH_BACKEND}" in cuda) UV_TORCH_BACKEND="cu128" ;; esac; \
    if [[ "${UV_TORCH_BACKEND}" == "musa" && "${BUILD_TARGET}" != "worker-musa" ]]; then \
        echo "TORCH_BACKEND=musa requires BUILD_TARGET=worker-musa" >&2; exit 2; \
    fi; \
    SELECTED_EXTRAS="${EXTRAS:-${DEFAULT_EXTRAS}}"; \
    printf '%s\n' "${BUILD_TARGET}" > /etc/crs-target; \
    EXTRA_ARGS=(); \
    IFS=',' read -ra EXTRA_LIST <<< "${SELECTED_EXTRAS}"; \
    for extra in "${EXTRA_LIST[@]}"; do \
        if [[ -n "${extra}" ]]; then EXTRA_ARGS+=(--extra "${extra}"); fi; \
    done; \
    SYNC_MODE=(--no-editable); \
    if [[ "${EDITABLE}" == "1" ]]; then SYNC_MODE=(); fi; \
    PY_BIN="$(uv python find "${PYTHON_VERSION}")"; \
    uv sync --frozen --no-dev --python "${PY_BIN}" \
        --no-install-package torch --no-install-package torchvision \
        "${SYNC_MODE[@]}" "${EXTRA_ARGS[@]}"; \
    readarray -t LOCK_TORCH < <("${PY_BIN}" -c 'import tomllib; d=tomllib.load(open("uv.lock","rb")); p={x["name"]: x["version"] for x in d["package"]}; print(p["torch"].split("+")[0]); print(p["torchvision"].split("+")[0])'); \
    TORCH_VERSION="${LOCK_TORCH[0]}"; \
    TORCHVISION_VERSION="${LOCK_TORCH[1]}"; \
    INDEX_ARGS=(); \
    if [[ "${UV_TORCH_BACKEND}" == "musa" ]]; then \
        if [[ "${CHINA_MIRROR}" == "aliyun" ]]; then \
            INDEX_ARGS=(--default-index "https://mirrors.aliyun.com/pypi/simple/"); \
        else \
            INDEX_ARGS=(--default-index "https://pypi.org/simple"); \
        fi; \
        uv pip install --python "${VIRTUAL_ENV}/bin/python" "${INDEX_ARGS[@]}" \
            "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" torch_musa; \
    else \
        if [[ "${UV_TORCH_BACKEND}" == "cu128" && "${CHINA_MIRROR}" == "aliyun" && -z "${PYTORCH_INDEX_URL}" ]]; then \
            echo "CHINA_MIRROR=aliyun for cu128 requires a verified PEP 503 wheel index in PYTORCH_INDEX_URL" >&2; \
            exit 2; \
        fi; \
        if [[ -n "${PYTORCH_INDEX_URL}" ]]; then \
            INDEX_ARGS=(--default-index "${PYTORCH_INDEX_URL}"); \
        elif [[ "${CHINA_MIRROR}" == "aliyun" ]]; then \
            INDEX_ARGS=(--default-index "https://mirrors.aliyun.com/pypi/simple/"); \
        else \
            INDEX_ARGS=(--torch-backend "${UV_TORCH_BACKEND}"); \
        fi; \
        uv pip install --python "${VIRTUAL_ENV}/bin/python" \
            "${INDEX_ARGS[@]}" \
            "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"; \
    fi; \
    uv pip check; \
    python tools/docker_smoke.py --target "${BUILD_TARGET}" --python-version "${PYTHON_VERSION}"; \
    printf 'export GENESIS_BACKEND=%s\n' "${GENESIS_BACKEND_VALUE}" > /etc/crs-genesis-env; \
    rm -rf /root/.cache/uv /tmp/pip-*

COPY --chmod=0755 tools/docker_entrypoint.sh /usr/local/bin/crs-entrypoint

# Keep package installation intact for non-root, read-only-root container runs.
# Runtime caches and artifact writes go to explicit K8s volumes.
USER ${USERNAME}
ENTRYPOINT ["/usr/local/bin/crs-entrypoint"]

# Default target read from /etc/crs-target; never runs gs.init at container start.
CMD ["python", "tools/docker_smoke.py"]
