#!/usr/bin/env bash
# Fetches all benchmark datasets into data/ and verifies SHA256 pins.
# Datasets are never committed (data/ is gitignored); this script IS the
# reproducibility contract (milestone M0/§9).
#
# Usage:
#   scripts/fetch_datasets.sh                 fetch + verify everything
#   scripts/fetch_datasets.sh --print-hashes  download FRESH copies to a scratch
#                                             dir (never into data/) and print
#                                             their hashes, for adding pins
#
# Guarantees:
#   - a file exists at its canonical data/ path ONLY if it matched its pin
#   - any failure (download, hash, decompress) exits nonzero with a summary
#   - decompressed BAL .txt files are regenerated whenever their .bz2 changes
#
# Sources (cite when publishing results):
#   2D/3D pose graphs: https://lucacarlone.mit.edu/datasets/
#     2D g2o: Carlone & Censi, T-RO 2014. 3D g2o: Carlone, Tron, Daniilidis,
#     Dellaert, ICRA 2015. TORO: Carlone et al., IJRR 2014.
#   Bundle adjustment: https://grail.cs.washington.edu/projects/bal/
#     Agarwal, Snavely, Seitz, Szeliski, ECCV 2010.
set -euo pipefail

cd "$(dirname "$0")/.."
DATA_DIR="data"

MODE="${1:-fetch}"
if [[ "${MODE}" != "fetch" && "${MODE}" != "--print-hashes" ]]; then
  echo "usage: $0 [--print-hashes]" >&2
  exit 2
fi

BAL_BASE="https://grail.cs.washington.edu/projects/bal/data/ladybug"

# name|relative path|sha256|url
# Pins computed 2026-07-05 via `--print-hashes` from the canonical sources.
DATASETS=(
  # --- 2D pose graphs, g2o format ---
  "INTEL|pgo2d/input_INTEL_g2o.g2o|e648e42b1f24ab01cce76f56c8d8dad0b606f712afe2b92356bf26f195c602be|https://www.dropbox.com/s/vcz8cag7bo0zlaj/input_INTEL_g2o.g2o?dl=1"
  "MIT|pgo2d/input_MITb_g2o.g2o|e5922be0d0689c7a5bc04c58adf3a8e697e240bdd7691cc4218470eaf92956eb|https://www.dropbox.com/s/d8fcn1jg1mebx8f/input_MITb_g2o.g2o?dl=1"
  "M3500|pgo2d/input_M3500_g2o.g2o|1883593980e602b11bd0ba95799c969e59ee8a6892bdb2a3a48f495459efe9d8|https://www.dropbox.com/s/gmdzo74b3tzvbrw/input_M3500_g2o.g2o?dl=1"
  "M3500a|pgo2d/input_M3500a_g2o.g2o|34deb00c3ff7206048d805c612c545cd8764ac3a7fd933a4ee2d3419fc3a0b8f|https://www.dropbox.com/s/m9e866tdr2jlhf6/input_M3500a_g2o.g2o?dl=1"
  "M3500b|pgo2d/input_M3500b_g2o.g2o|55342238a0d45d724ce590202f4c3ad3004e02c3d770e029677030b50a632f48|https://www.dropbox.com/s/4tugr2hf8janxr3/input_M3500b_g2o.g2o?dl=1"
  "M3500c|pgo2d/input_M3500c_g2o.g2o|01c8a6b505e63386d5d12fbb1d6aadb95f564294e6e3805eb8accf6aaa6b656e|https://www.dropbox.com/s/6plsfzadfc1959r/input_M3500c_g2o.g2o?dl=1"
  # --- 2D pose graphs, TORO format ---
  "M10000|pgo2d/M10000_P_toro.graph|fe3f14de6f510c403163a374ca0894c21941ef00962038265c7571001c1e0c7b|https://www.dropbox.com/s/in3dlnrxfhddfti/M10000_P_toro.graph?dl=1"
  # --- 3D pose graphs, g2o format ---
  "sphere-a|pgo3d/sphere_bignoise_vertex3.g2o|484aa1999084d353d83725ba1d992cb709ad3a7e6c396155cc8e87a059c645db|https://www.dropbox.com/s/ej5hb1ckcp3x42u/sphere_bignoise_vertex3.g2o?dl=1"
  "torus|pgo3d/torus3D.g2o|1ef8831023b372188d33ca63ce0da079d51df89364df71f2bce1c5c7c69ed5ec|https://www.dropbox.com/s/o95o2lbvww1100r/torus3D.g2o?dl=1"
  "cube|pgo3d/grid3D.g2o|f5dd7a17bf8b9c39890b14f9bb0c1e8366a7490f01714e43e3bc03f52cf414e7|https://www.dropbox.com/s/gjw9xl3t632gbrk/grid3D.g2o?dl=1"
  "garage|pgo3d/parking-garage.g2o|3ac0a31bfb601d7455d451e2546655cb5dececf51a7823f57c8a7e0fe1ca6527|https://www.dropbox.com/s/zu23p8d522qccor/parking-garage.g2o?dl=1"
  "cubicle|pgo3d/cubicle.g2o|f7781d485383cec86d47d7650970132c36d6f3a1f4e5d62a49b7f8245c0a6465|https://www.dropbox.com/s/twpqdfphdw4md94/cubicle.g2o?dl=1"
  "rim|pgo3d/rim.g2o|9cc9b0d8e5f080c5a029605e6cffd304f3c74d404d13f6329d942c473591155b|https://www.dropbox.com/s/25qijwvfpmzh257/rim.g2o?dl=1"
  # --- Bundle adjustment (BAL, Ladybug), bz2-compressed ---
  "bal-49|bal/problem-49-7776-pre.txt.bz2|1ccb15701a92a8ad909d30860a0108cd3f2d7916c1ecf2851e59a6198b9de6b0|${BAL_BASE}/problem-49-7776-pre.txt.bz2"
  "bal-73|bal/problem-73-11032-pre.txt.bz2|136d1b3814309cd1909dc5ab598fb5dcf83988ee47568c97a05804135721756c|${BAL_BASE}/problem-73-11032-pre.txt.bz2"
  "bal-138|bal/problem-138-19878-pre.txt.bz2|0b7016e233ed8e0a4aa7dec79cca3d7dd6ffc40fd01846e1d0c9d2de1247a2b2|${BAL_BASE}/problem-138-19878-pre.txt.bz2"
  "bal-318|bal/problem-318-41628-pre.txt.bz2|228ee2613466e25e81821ca424044065c030913a5e5eb2feeac2246f0890ef63|${BAL_BASE}/problem-318-41628-pre.txt.bz2"
)

download() {  # download <url> <outfile>; hard failure if curl fails
  if ! curl --location --fail --silent --show-error --retry 3 -o "$2" "$1"; then
    rm -f "$2"
    return 1
  fi
  [[ -s "$2" ]]  # empty download is a failure too
}

print_hash_one() {  # never touches data/ — fresh download into scratch
  local name="$1" url="$4"
  local scratch="${SCRATCH_DIR}/${name}"
  if ! download "${url}" "${scratch}"; then
    echo "FAIL          ${name}: download failed (${url})" >&2
    return 1
  fi
  echo "HASH ${name} $(sha256sum "${scratch}" | cut -d' ' -f1)"
}

fetch_one() {
  local name="$1" path="$2" sha="$3" url="$4"
  local dest="${DATA_DIR}/${path}"
  mkdir -p "$(dirname "${dest}")"

  if [[ -f "${dest}" ]]; then
    if echo "${sha}  ${dest}" | sha256sum --check --quiet 2>/dev/null; then
      echo "OK (cached)   ${name}"
      return 0
    fi
    echo "stale         ${name}: cached file no longer matches pin, refetching"
    rm -f "${dest}"
  fi

  echo "fetching      ${name}"
  if ! download "${url}" "${dest}.tmp"; then
    echo "FAIL          ${name}: download failed (${url})" >&2
    return 1
  fi
  if ! echo "${sha}  ${dest}.tmp" | sha256sum --check --quiet; then
    echo "FAIL          ${name}: SHA256 mismatch (got $(sha256sum "${dest}.tmp" | cut -d' ' -f1))" >&2
    rm -f "${dest}.tmp"
    return 1
  fi
  mv "${dest}.tmp" "${dest}"
  echo "OK (fetched)  ${name}"
}

decompress_bal() {  # regenerate .txt when missing or older than its verified .bz2
  local f out
  for f in "${DATA_DIR}"/bal/*.txt.bz2; do
    [[ -e "${f}" ]] || continue
    out="${f%.bz2}"
    if [[ ! -f "${out}" || "${f}" -nt "${out}" ]]; then
      if ! bunzip2 --stdout "${f}" > "${out}.tmp"; then
        rm -f "${out}.tmp"
        echo "FAIL          decompress ${f}" >&2
        return 1
      fi
      mv "${out}.tmp" "${out}"
      echo "decompressed  $(basename "${out}")"
    fi
  done
}

if [[ "${MODE}" == "--print-hashes" ]]; then
  SCRATCH_DIR="$(mktemp -d)"
  trap 'rm -rf "${SCRATCH_DIR}"' EXIT
  failures=0
  for entry in "${DATASETS[@]}"; do
    IFS='|' read -r name path sha url <<< "${entry}"
    print_hash_one "${name}" "${path}" "${sha}" "${url}" || failures=$((failures + 1))
  done
  if [[ "${failures}" -gt 0 ]]; then
    echo "ERROR: ${failures} download(s) failed — hashes above are incomplete." >&2
    exit 1
  fi
  exit 0
fi

failures=0
for entry in "${DATASETS[@]}"; do
  IFS='|' read -r name path sha url <<< "${entry}"
  fetch_one "${name}" "${path}" "${sha}" "${url}" || failures=$((failures + 1))
done

if [[ "${failures}" -gt 0 ]]; then
  echo "ERROR: ${failures} dataset(s) failed verification." >&2
  exit 1
fi

decompress_bal
echo "All datasets present and verified."
