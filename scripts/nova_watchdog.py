#!/usr/bin/env python3
"""Watchdog supervisor for nova_gauntlet.py with stall detection, 10-minute status reports, and call-on-stop hook.

Features:
  - Launches and supervises nova_gauntlet.py
  - Monitors PID liveness + heartbeat.json freshness (auto-kills & restarts on stall)
  - Emits a 10-minute (600s) rolling status update to watchdog_status.json + macOS notification
  - Fires a "call on stop" hook whenever the run finishes, stalls out, or halts:
      * Writes STOP_ALERT.json with exact stop reason, exit code, log tail, and scorecard summary
      * Triggers macOS Notification Center + optional spoken alert (`say`)
      * Runs any user-supplied `--on-stop-cmd` with STOP_REASON / STOP_ALERT_PATH / SCORECARD_PATH env vars
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "nova_gauntlet"
GAUNTLET_SCRIPT = REPO_ROOT / "scripts" / "nova_gauntlet.py"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def mac_notify(title: str, message: str, speak: bool = False) -> None:
    safe_title = title.replace('"', "'")
    safe_msg = message.replace('"', "'")[:220]
    try:
        subprocess.run(
            ["osascript", "-e", f'display notification "{safe_msg}" with title "{safe_title}"'],
            capture_output=True,
            timeout=5,
        )
    except Exception:
        pass
    if speak:
        try:
            subprocess.Popen(["say", f"{safe_title}. {safe_msg}"])
        except Exception:
            pass


def tail_file(path: Path, n: int = 35) -> list[str]:
    if not path.is_file():
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except Exception:
        return []


def fire_on_stop(
    out_dir: Path,
    reason: str,
    exit_code: int | None,
    restarts: int,
    log_path: Path,
    on_stop_cmd: str | None,
    speak: bool,
) -> Path:
    card = read_json_safe(out_dir / "scorecard.json")
    hb = read_json_safe(out_dir / "heartbeat.json")
    alert_path = out_dir / "STOP_ALERT.json"
    alert = {
        "stopped_at": utc_now(),
        "reason": reason,
        "exit_code": exit_code,
        "restarts": restarts,
        "last_heartbeat": hb,
        "scorecard_summary": card.get("summary") if isinstance(card, dict) else None,
        "log_tail": tail_file(log_path, 35),
    }
    write_json_atomic(alert_path, alert)

    score_str = ""
    if alert["scorecard_summary"]:
        sc = alert["scorecard_summary"]
        score_str = f" Score {sc.get('overall_score')}/100 ({sc.get('probes_passed')}/{sc.get('probes_total')})."
    msg = f"{reason} (restarts={restarts}).{score_str}"
    print(f"[watchdog:STOP] {msg}", flush=True)
    mac_notify("NOVA Watchdog Stopped", msg, speak=speak)

    if on_stop_cmd:
        env = os.environ.copy()
        env["STOP_REASON"] = reason
        env["STOP_ALERT_PATH"] = str(alert_path)
        env["SCORECARD_PATH"] = str(out_dir / "SCORECARD.md")
        try:
            subprocess.run(on_stop_cmd, shell=True, env=env, timeout=30)
        except Exception as exc:
            print(f"[watchdog] on_stop_cmd failed: {exc}", file=sys.stderr, flush=True)
    return alert_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Watchdog supervisor for NOVA gauntlet with call-on-stop.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--stall-seconds", type=int, default=210, help="Kill & restart if heartbeat stale > N sec")
    ap.add_argument("--poll-seconds", type=int, default=5, help="Watchdog poll interval")
    ap.add_argument("--report-interval", type=int, default=600, help="Rolling status report interval (default 600s = 10m)")
    ap.add_argument("--max-restarts", type=int, default=5, help="Max auto-restarts before halting")
    ap.add_argument("--on-stop-cmd", default=None, help="Optional shell command called on stop")
    ap.add_argument("--quiet", action="store_true", help="Disable spoken `say` alert on stop")
    ap.add_argument("gauntlet_args", nargs=argparse.REMAINDER, help="Arguments passed after `--` to nova_gauntlet.py")
    args = ap.parse_args()

    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hb_path = out_dir / "heartbeat.json"
    status_path = out_dir / "watchdog_status.json"
    log_path = out_dir / "gauntlet.log"
    stop_alert_path = out_dir / "STOP_ALERT.json"
    if stop_alert_path.exists():
        stop_alert_path.unlink(missing_ok=True)

    extra = [a for a in args.gauntlet_args if a != "--"]
    cmd = [sys.executable, str(GAUNTLET_SCRIPT), "--out-dir", str(out_dir), *extra]

    stop_requested = {"flag": False, "sig": None}

    def _handle_sig(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True
        stop_requested["sig"] = signum

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    restarts = 0
    last_report = time.monotonic()
    proc: subprocess.Popen[str] | None = None

    def spawn() -> subprocess.Popen[str]:
        log_fh = log_path.open("a", encoding="utf-8")
        log_fh.write(f"\n=== WATCHDOG SPAWN at {utc_now()} cmd={' '.join(cmd)} ===\n")
        log_fh.flush()
        return subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True, cwd=str(REPO_ROOT))

    proc = spawn()
    print(f"[watchdog] started pid={proc.pid} out_dir={out_dir}", flush=True)

    while True:
        if stop_requested["flag"]:
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            fire_on_stop(
                out_dir,
                f"stopped_by_signal_{stop_requested['sig']}",
                proc.returncode if proc else None,
                restarts,
                log_path,
                args.on_stop_cmd,
                speak=not args.quiet,
            )
            write_json_atomic(status_path, {"state": "stopped", "reason": "signal", "updated_at": utc_now()})
            return 0

        rc = proc.poll()
        hb = read_json_safe(hb_path)
        hb_age = None
        if hb_path.is_file():
            hb_age = round(time.time() - hb_path.stat().st_mtime, 1)

        write_json_atomic(status_path, {
            "state": "watching" if rc is None else "exited",
            "watchdog_pid": os.getpid(),
            "child_pid": proc.pid,
            "child_returncode": rc,
            "restarts": restarts,
            "heartbeat_age_s": hb_age,
            "heartbeat": hb,
            "updated_at": utc_now(),
        })

        # 10-minute rolling check-in
        if time.monotonic() - last_report >= args.report_interval:
            last_report = time.monotonic()
            probe_lbl = hb.get("current_probe") if isinstance(hb, dict) else "unknown"
            done = hb.get("completed_probes") if isinstance(hb, dict) else "?"
            tot = hb.get("total_probes") if isinstance(hb, dict) else "?"
            summary = f"Alive (pid={proc.pid}, restarts={restarts}): probe={probe_lbl} ({done}/{tot}), hb_age={hb_age}s"
            print(f"[watchdog:10m] {summary}", flush=True)
            mac_notify("NOVA Watchdog 10m Check", summary, speak=False)

        # Child exited
        if rc is not None:
            if rc == 0:
                fire_on_stop(out_dir, "completed_cleanly", rc, restarts, log_path, args.on_stop_cmd, speak=not args.quiet)
                write_json_atomic(status_path, {"state": "completed", "child_returncode": 0, "updated_at": utc_now()})
                return 0
            if restarts < args.max_restarts:
                restarts += 1
                print(f"[watchdog] child crashed rc={rc}; restarting ({restarts}/{args.max_restarts})", flush=True)
                time.sleep(3)
                proc = spawn()
                continue
            fire_on_stop(
                out_dir,
                f"max_restarts_exceeded_last_rc_{rc}",
                rc,
                restarts,
                log_path,
                args.on_stop_cmd,
                speak=not args.quiet,
            )
            write_json_atomic(status_path, {"state": "failed", "child_returncode": rc, "restarts": restarts, "updated_at": utc_now()})
            return rc

        # Stall detection
        if hb_age is not None and hb_age > args.stall_seconds:
            print(f"[watchdog] STALL detected (heartbeat_age={hb_age}s > {args.stall_seconds}s); killing pid={proc.pid}", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            if restarts < args.max_restarts:
                restarts += 1
                proc = spawn()
                continue
            fire_on_stop(
                out_dir,
                f"stalled_heartbeat_{hb_age}s_max_restarts",
                proc.returncode,
                restarts,
                log_path,
                args.on_stop_cmd,
                speak=not args.quiet,
            )
            write_json_atomic(status_path, {"state": "stalled", "restarts": restarts, "updated_at": utc_now()})
            return 124

        time.sleep(max(1, args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
