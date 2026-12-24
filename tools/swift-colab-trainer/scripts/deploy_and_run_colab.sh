#!/usr/bin/env bash
set -euo pipefail

SESSION="photon-w13"
BINARY=""
CONFIG=""
REMOTE_DIR="/content/swift_trainer"
MODE="train"
MAX_RESTARTS=3
DEADLINE_SECONDS=3600
DRY_RUN=0

usage() {
  cat <<'EOF'
usage: deploy_and_run_colab.sh --session name --binary path --config path [--mode train|finetune|telemetry|bench] [--remote-dir path] [--max-restarts n] [--deadline-seconds s] [--dry-run]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --session) SESSION="$2"; shift 2 ;;
    --binary) BINARY="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    --max-restarts) MAX_RESTARTS="$2"; shift 2 ;;
    --deadline-seconds) DEADLINE_SECONDS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown flag: $1" >&2; usage; exit 2 ;;
  esac
done

[[ -n "${BINARY}" && -n "${CONFIG}" ]] || { usage; exit 2; }
[[ -f "${CONFIG}" ]] || { echo "error: config not found: ${CONFIG}" >&2; exit 1; }
if [[ "${DRY_RUN}" -eq 0 && ! -f "${BINARY}" ]]; then
  echo "error: binary not found: ${BINARY}" >&2
  exit 1
fi

case "${MODE}" in
  train|finetune|telemetry|bench) ;;
  *) echo "error: invalid mode: ${MODE}" >&2; exit 2 ;;
esac

if [[ ! "${SESSION}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "error: invalid session: ${SESSION}" >&2
  exit 2
fi
if [[ ! "${REMOTE_DIR}" =~ ^[A-Za-z0-9_./-]+$ || "${REMOTE_DIR}" == *".."* ]]; then
  echo "error: invalid remote-dir: ${REMOTE_DIR}" >&2
  exit 2
fi
if [[ ! "${MAX_RESTARTS}" =~ ^(0|[1-9][0-9]?)$ ]] || (( MAX_RESTARTS > 20 )); then
  echo "error: invalid max-restarts (must be decimal 0..20): ${MAX_RESTARTS}" >&2
  exit 2
fi
if [[ ! "${DEADLINE_SECONDS}" =~ ^[1-9][0-9]{0,4}$ ]] || (( DEADLINE_SECONDS > 86400 )); then
  echo "error: invalid deadline-seconds (must be decimal 1..86400): ${DEADLINE_SECONDS}" >&2
  exit 2
fi

echo "[deploy] session=${SESSION} mode=${MODE} remote=${REMOTE_DIR} max_restarts=${MAX_RESTARTS} deadline=${DEADLINE_SECONDS}s"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] would ensure ${REMOTE_DIR}/checkpoints, upload ${BINARY} and ${CONFIG} to ${SESSION}:${REMOTE_DIR}"
  echo "[dry-run] would start supervised runner with SIGTERM forwarding, overall deadline, and bounded restarts"
  exit 0
fi

colab exec -s "${SESSION}" --timeout 20 <<EOF
import subprocess
subprocess.check_call(["mkdir", "-p", "${REMOTE_DIR}/checkpoints"])
EOF

colab upload -s "${SESSION}" "${BINARY}" "${REMOTE_DIR}/basalt-colab-trainer"
colab upload -s "${SESSION}" "${CONFIG}" "${REMOTE_DIR}/config.json"

colab exec -s "${SESSION}" --timeout 30 <<EOF
import subprocess
remote_script = """
set -euo pipefail
chmod +x ${REMOTE_DIR}/basalt-colab-trainer
cat > ${REMOTE_DIR}/supervise.sh <<'SUP'
#!/usr/bin/env bash
set -euo pipefail
CHILD_PID=""
forward_sig() {
  if [[ -n "\${CHILD_PID}" ]]; then
    kill -TERM "\${CHILD_PID}" 2>/dev/null || true
    wait "\${CHILD_PID}" 2>/dev/null || true
  fi
  exit 143
}
trap forward_sig TERM INT
START_SEC=\$(date +%s)
OVERALL_END=\$(( START_SEC + ${DEADLINE_SECONDS} ))
attempt=0
while (( attempt <= ${MAX_RESTARTS} )); do
  NOW_SEC=\$(date +%s)
  REM=\$(( OVERALL_END - NOW_SEC ))
  if (( REM <= 0 )); then
    echo "[supervise] overall deadline exhausted" >> ${REMOTE_DIR}/runner.log
    exit 0
  fi
  echo "[supervise] attempt=\${attempt} mode=${MODE} remaining=\${REM}s" >> ${REMOTE_DIR}/runner.log
  if command -v timeout >/dev/null 2>&1; then
    timeout -s TERM -k 10 "\${REM}" ${REMOTE_DIR}/basalt-colab-trainer ${MODE} --config ${REMOTE_DIR}/config.json --deadline-seconds "\${REM}" >> ${REMOTE_DIR}/runner.log 2>&1 &
  else
    ${REMOTE_DIR}/basalt-colab-trainer ${MODE} --config ${REMOTE_DIR}/config.json --deadline-seconds "\${REM}" >> ${REMOTE_DIR}/runner.log 2>&1 &
  fi
  CHILD_PID="\$!"
  rc=0
  wait "\${CHILD_PID}" || rc=\$?
  if (( rc == 0 )); then
    echo "[supervise] clean exit" >> ${REMOTE_DIR}/runner.log
    exit 0
  fi
  echo "[supervise] exit=\${rc}" >> ${REMOTE_DIR}/runner.log
  if (( attempt >= ${MAX_RESTARTS} )); then
    exit "\${rc}"
  fi
  attempt=\$(( attempt + 1 ))
  SLEEP_S=\$(( attempt * 2 ))
  REM_AFTER=\$(( OVERALL_END - \$(date +%s) ))
  if (( REM_AFTER <= 0 )); then
    exit "\${rc}"
  fi
  if (( SLEEP_S > REM_AFTER )); then
    SLEEP_S="\${REM_AFTER}"
  fi
  sleep "\${SLEEP_S}"
done
exit 1
SUP
chmod +x ${REMOTE_DIR}/supervise.sh
nohup bash ${REMOTE_DIR}/supervise.sh >/dev/null 2>&1 &
echo "SUPERVISOR_PID=\$!"
"""
print(subprocess.check_output(["bash", "-lc", remote_script]).decode())
EOF
