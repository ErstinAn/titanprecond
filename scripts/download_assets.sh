#!/usr/bin/env bash
# Download the tokenizer / HF config assets the training configs expect.
#
# The configs resolve `hf_assets_path` to <repo>/assets/hf/<model>, mirroring
# torchtitan's own layout. These files are not committed (see .gitignore): they
# are large and redistributing them is the upstream model's business, not ours.
#
# Plain curl against the HF resolve endpoint rather than the `hf` CLI: the CLI
# pulls in huggingface_hub, writes a .cache/ tree next to the assets, and takes a
# lock that has been observed to hang behind an HTTP proxy on the larger files.
#
# Usage:
#   bash scripts/download_assets.sh              # Qwen/Qwen3-0.6B (default)
#   bash scripts/download_assets.sh Qwen/Qwen3-1.7B
set -euo pipefail

REPO="${1:-Qwen/Qwen3-0.6B}"
REVISION="${HF_REVISION:-main}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/assets/hf/${REPO##*/}"
BASE="https://huggingface.co/${REPO}/resolve/${REVISION}"

# tokenizer.json is what torchtitan actually loads; the rest are for completeness
# and are best-effort (not every repo publishes all of them).
REQUIRED=(tokenizer.json tokenizer_config.json)
OPTIONAL=(config.json generation_config.json vocab.json merges.txt special_tokens_map.json)

mkdir -p "${DEST}"

fetch() {  # fetch <filename> <required?>
    local name="$1" required="$2" code
    code=$(curl -sSL -w '%{http_code}' -o "${DEST}/${name}.part" "${BASE}/${name}" || echo 000)
    if [ "${code}" = "200" ] && [ -s "${DEST}/${name}.part" ]; then
        mv "${DEST}/${name}.part" "${DEST}/${name}"
        printf '  %-26s %10d bytes\n' "${name}" "$(wc -c < "${DEST}/${name}")"
        return 0
    fi
    rm -f "${DEST}/${name}.part"
    if [ "${required}" = "required" ]; then
        echo "ERROR: ${name} could not be downloaded from ${BASE} (HTTP ${code})." >&2
        exit 1
    fi
    printf '  %-26s skipped (HTTP %s)\n' "${name}" "${code}"
}

echo "Downloading ${REPO} (${REVISION}) -> ${DEST}"
for f in "${REQUIRED[@]}"; do fetch "$f" required; done
for f in "${OPTIONAL[@]}"; do fetch "$f" optional; done
echo "Done."
