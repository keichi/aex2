#!/bin/bash
#
# Serve the OISST daily files over OPeNDAP with THREDDS, the server NOAA PSL itself
# serves OISST with. Run on aex2-eval1; listens on 8080.
#
# Usage: usecases/opendap/run.sh   (Ctrl-C stops it)

set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${USECASE_DATA:-/mnt/data/usecases}
IMAGE=unidata/thredds-docker:5.11

command -v docker >/dev/null || sudo apt-get install -y docker.io
mkdir -p "$HOME/thredds"
"$ROOT/.venv/bin/python" "$ROOT/usecases/opendap/mkcatalog.py" "$DATA/oisst" "$HOME/thredds/catalog.xml"
exec sudo docker run --rm --name thredds -p 8080:8080 \
    -v "$DATA/oisst:/data/oisst:ro" \
    -v "$HOME/thredds/catalog.xml:/usr/local/tomcat/content/thredds/catalog.xml" \
    "$IMAGE"
