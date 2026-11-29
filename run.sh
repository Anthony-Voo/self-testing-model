#!/usr/bin/env bash
# Background control for the never-ending self-play trainer.
#   ./run.sh start [extra args]   ./run.sh stop   ./run.sh status   ./run.sh logs
set -euo pipefail
cd "$(dirname "$0")"
RUN_DIR="${RUN_DIR:-runs/default}"; PID="$RUN_DIR/trainer.pid"; OUT="$RUN_DIR/stdout.log"
mkdir -p "$RUN_DIR"
alive() { [[ -f "$PID" ]] && kill -0 "$(cat "$PID")" 2>/dev/null; }
case "${1:-status}" in
  start) shift || true
    if alive; then echo "already running (pid $(cat "$PID"))"; exit 0; fi
    nohup nice -n 10 python3 -m ghostgate.selfplay --run-dir "$RUN_DIR" "$@" >>"$OUT" 2>&1 &
    echo $! >"$PID"; echo "started pid $! -> $OUT" ;;
  stop)  if alive; then kill -TERM "$(cat "$PID")"; echo "stopping (checkpoint is saved on exit)"; else echo "not running"; fi ;;
  status) if alive; then echo "running (pid $(cat "$PID"))"; else echo "not running"; fi
    grep '"eval"\|level_up' "$RUN_DIR/log.jsonl" 2>/dev/null | tail -3 || true ;;
  logs)  tail -f "$OUT" ;;
  *) echo "usage: $0 {start|stop|status|logs}"; exit 1 ;;
esac
