#!/usr/bin/env bash
# Requires an existing CUDA-enabled torch/torchvision environment and nvcc.
set -euo pipefail
cd "$(dirname "$0")/.."
python -c "import torch, torchvision; assert torch.cuda.is_available(), 'CUDA torch is required'"
python -m venv --system-site-packages "${FW_ENV:-.venv}"
source env.sh
for tool in git curl nvcc ffmpeg tar unzip; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
mkdir -p vendor
checkout_dependency() {
    local name="$1" repo="$2" rev="$3" dir="vendor/$1"
    if [[ ! -d "$dir/.git" ]]; then
        git init -q "$dir"
        git -C "$dir" remote add origin "https://github.com/$repo.git"
        git -C "$dir" fetch -q --depth=1 origin "$rev"
        git -C "$dir" checkout -q --detach FETCH_HEAD
    fi
    if [[ "$(git -C "$dir" rev-parse HEAD)" != "$rev" ]]; then
        echo "Expected $name revision $rev at $dir" >&2
        exit 1
    fi
}
checkout_dependency LHM aigc3d/LHM 4f88aaeb3629249fbbddb4d0784a06962d9e1338
checkout_dependency BasicSR XPixelGroup/BasicSR 8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a
checkout_dependency pytorch3d facebookresearch/pytorch3d 3556b4c061c2e85faa53415a7db8fd00bfe523ad
checkout_dependency diff-gaussian-rasterization ashawkey/diff-gaussian-rasterization 8829d14f814fccdaf840b7b0f3021a616583c0a1
checkout_dependency sapiens2 facebookresearch/sapiens2 7e5bae88456ac418ff0e58e74106c9fe192055d4
git -C vendor/diff-gaussian-rasterization submodule update --init --recursive
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation chumpy==0.70
python -m pip install --no-build-isolation --no-deps ./vendor/pytorch3d ./vendor/diff-gaussian-rasterization ./vendor/BasicSR
python -m pytest -q tests
