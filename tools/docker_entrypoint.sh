#!/bin/sh
set -eu

CRS_ENV_FILE="${CRS_GENESIS_ENV_FILE:-/etc/crs-genesis-env}"
if [ -z "${GENESIS_BACKEND:-}" ] && [ -f "${CRS_ENV_FILE}" ]; then
    . "${CRS_ENV_FILE}"
    export GENESIS_BACKEND
fi

exec "$@"
