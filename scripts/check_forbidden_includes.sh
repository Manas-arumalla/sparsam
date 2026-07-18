#!/usr/bin/env bash
# Dependency-policy enforcement: the core library must not include any
# external solver, Lie group, sparse linear algebra, or autodiff library.
# Eigen is allowed for dense fixed-size types ONLY — its sparse and
# sparse-solver modules are not.
#
# Usage:
#   scripts/check_forbidden_includes.sh              scan src/
#   scripts/check_forbidden_includes.sh --self-test  verify the pattern itself
#
# Fails CLOSED: a scan error (missing src/, grep failure) is a failure, not a
# pass. The pattern tolerates any path prefix (e.g. <eigen3/Eigen/Sparse>).
set -euo pipefail

cd "$(dirname "$0")/.."

# ([^">]*/)? lets a banned name appear behind any prefix (eigen3/, thirdparty/).
# Eigen decomposition headers are banned per ADR-5: ALL factorizations are
# hand-written; core may include only Eigen/Core and Eigen/Geometry.
PATTERN='#[[:space:]]*include[[:space:]]*[<"]([^">]*/)?((gtsam|g2o|ceres|sophus|Sophus|manif)/|cholmod|CHOLMOD|suitesparse|SuiteSparse|Eigen/(Sparse|Eigen[">]|Dense|Cholesky|LU|QR|SVD|Eigenvalues|Householder|Jacobi|OrderingMethods|IterativeLinearSolvers|MetisSupport|KLUSupport|UmfPackSupport|SuperLUSupport|PardisoSupport|SPQRSupport|CholmodSupport)|unsupported/Eigen)'

# The include gate alone cannot catch USE of decomposition types pulled in
# transitively (Eigen/Geometry includes SVD/LU internally — the residual gap
# ADR-5 assigned to review). Closed at the M8 exit review (M8 review finding A-G1): ban
# the decomposition CLASS NAMES and member-call spellings in src/ too.
# `.inverse(` stays allowed — Lie types legitimately own that name.
USE_PATTERN='Eigen[[:space:]]*::[[:space:]]*(SelfAdjointEigenSolver|EigenSolver|GeneralizedEigenSolver|ComplexEigenSolver|LLT|LDLT|JacobiSVD|BDCSVD|HouseholderQR|ColPivHouseholderQR|FullPivHouseholderQR|CompleteOrthogonalDecomposition|FullPivLU|PartialPivLU)\b|\.(llt|ldlt|jacobiSvd|bdcSvd|householderQr|colPivHouseholderQr|fullPivHouseholderQr|completeOrthogonalDecomposition|fullPivLu|partialPivLu|eigenvalues|selfadjointView[[:space:]]*<[^>]*>\(\)\.llt)[[:space:]]*\('

if [[ "${1:-}" == "--self-test" ]]; then
  must_flag=(
    '#include <gtsam/inference/Symbol.h>'
    '#include "g2o/core/sparse_optimizer.h"'
    '#include <ceres/ceres.h>'
    '#include <sophus/se3.hpp>'
    '#include <manif/SE3.h>'
    '#include <Eigen/Sparse>'
    '#include <Eigen/SparseCholesky>'
    '#include <eigen3/Eigen/Sparse>'
    '#include <Eigen/Eigen>'
    '#include <Eigen/IterativeLinearSolvers>'
    '#include <Eigen/OrderingMethods>'
    '#include <unsupported/Eigen/MatrixFunctions>'
    '#include <suitesparse/cholmod.h>'
    '#include <cholmod.h>'
    '#include <Eigen/Dense>'
    '#include <Eigen/Cholesky>'
    '#include <Eigen/LU>'
    '#include <Eigen/QR>'
    '#include <Eigen/SVD>'
    '#include <Eigen/Eigenvalues>'
    '#include <Eigen/Householder>'
    '#include <Eigen/Jacobi>'
  )
  must_pass=(
    '#include <Eigen/Core>'
    '#include <Eigen/Geometry>'
    '#include <vector>'
    '#include "sparsam/version.hpp"'
  )
  use_must_flag=(
    'Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(m);'
    'Eigen::LLT<Eigen::MatrixXd> llt(h);'
    'Eigen::JacobiSVD<Eigen::Matrix3d> svd(r);'
    'Eigen::FullPivLU<Eigen::MatrixXd> lu(a);'
    'const auto x = h.llt().solve(b);'
    'const auto x = h.ldlt().solve(b);'
    'const auto s = m.jacobiSvd(flags);'
    'const auto e = m.eigenvalues();'
    'const auto q = m.householderQr();'
  )
  use_must_pass=(
    'const SE3 inv = pose.inverse();'
    'return q_.inverse();'
    'const Eigen::Matrix3d rt = r.transpose();'
    'const double d = m.determinant();'
    'lowerInverse(l)'
  )
  for s in "${must_flag[@]}"; do
    grep -qE "${PATTERN}" <<<"${s}" || { echo "self-test FAIL: should flag: ${s}" >&2; exit 1; }
  done
  for s in "${must_pass[@]}"; do
    grep -qE "${PATTERN}" <<<"${s}" && { echo "self-test FAIL: should NOT flag: ${s}" >&2; exit 1; }
  done
  for s in "${use_must_flag[@]}"; do
    grep -qE "${USE_PATTERN}" <<<"${s}" || { echo "self-test FAIL: should flag use: ${s}" >&2; exit 1; }
  done
  for s in "${use_must_pass[@]}"; do
    grep -qE "${USE_PATTERN}" <<<"${s}" && { echo "self-test FAIL: should NOT flag use: ${s}" >&2; exit 1; }
  done
  echo "self-test OK (${#must_flag[@]}+${#use_must_flag[@]} flagged, ${#must_pass[@]}+${#use_must_pass[@]} allowed)"
  exit 0
fi

if [[ ! -d src ]]; then
  echo "ERROR: src/ not found — nothing was scanned (refusing to pass vacuously)." >&2
  exit 2
fi

set +e
hits=$(grep -rnE "${PATTERN}" src/)
rc=$?
set -e

if [[ ${rc} -eq 0 ]]; then
  echo "FORBIDDEN INCLUDE(S) IN CORE (dependency-policy violation):"
  echo "${hits}"
  exit 1
elif [[ ${rc} -ne 1 ]]; then
  echo "ERROR: grep failed with exit ${rc} — scan did not complete." >&2
  exit "${rc}"
fi

set +e
use_hits=$(grep -rnE "${USE_PATTERN}" src/)
use_rc=$?
set -e

if [[ ${use_rc} -eq 0 ]]; then
  echo "FORBIDDEN EIGEN DECOMPOSITION USE IN CORE (ADR-5 violation):"
  echo "${use_hits}"
  exit 1
elif [[ ${use_rc} -ne 1 ]]; then
  echo "ERROR: grep failed with exit ${use_rc} — scan did not complete." >&2
  exit "${use_rc}"
fi

echo "OK: no forbidden includes or decomposition use in src/."
