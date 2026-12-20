#!/usr/bin/env python3
"""Card eval for PR #131's GDP single-token graph replay protocol.

Protocol: branches/halo-mistral/evals/2026-12-19/gdp-graph/README.md
Design:   branches/halo-mistral/GDP-GRAPH.md

The script runs the five README arms against the mistral5 pack for both
HALO_MISTRAL_TC configurations (0 and 1), with kv_fp8 recorded (--kv bf16
default, --kv fp8 selects the FP8 KV/indexer caches).  It writes raw engine
stderr logs and timestamped stdout transcripts per run, summary.json, and a
README.md table under --out.  It reports raw values only and claims no speedup.

Exit codes: 0 all checks passed; 1 a check failed (token divergence, capture
count, timing/token-count gap, or an engine error line); 2 engine or setup
failure.

Serve protocol assumptions, read from the PR #131 source:
- `halocline --serve --model PACK ...` is a stdin/stdout line protocol
  (tests/program/stdin_stop_test.py, tools/greedy_identity.py).  Startup prints
  INFO lines and then `READY <max_context> stop` (session_engine.cpp
  init_after_input); INFO includes the session words (`kv=bf16|fp8`, and
  `proj=bf16-tc` when HALO_MISTRAL_TC=1, model.cpp info_words).
- A request is `GEN <max_new> [k=v ...] <id,id,...>` or
  `GENT <max_new> [k=v ...] <nbytes>` followed by exactly <nbytes> UTF-8 bytes
  (protocol.cpp take_text tokenizes in the engine).  Replies are
  `RESUME <n>`, `PT ...`, `PP ...`, `REUSED <n>`, `T <id>` per decoded token,
  and `DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <drafts
  accepted> <drafts offered> <reused> ...` (request_finish.cpp), or `ERR ...`.
- There is no RESET command in dispatch (src/program/serve/commands.cpp:
  BSTOP, BSCRIPT, BYIELD, ENC, PROBE, VRAM, SLEEP/WAKE, PMATCH/PFREE, SGEN,
  BGEN, QUIT, STOP).  The supported fresh-session path is a new request that
  starts at position 0: with `--prompt-cache 0`, Request::restore() sets
  resume=0 and calls session_reset() (request_restore.cpp), then Mistral5
  Session::prefill_chunk/decode_window at pos==0 calls reset_state(), which
  clears gdp_state_, conv_state_ and the KV/indexer caches (model.cpp).
  Graph execs stay in the session and replay after the reset.  `STOP` sets
  stop_req (protocol.cpp); the request ends with `DONE ... cancel ...`.
- `--spec 0` makes max_window()==1 (adapter.cpp finish_flags / model.cpp), so
  every decode window is one row, the only call graph_plan_decision accepts
  (is_decode && T==1 && need_logits, graph_plan.hpp).
- `--diag-no-gdp-graphs` poisons the session at construction (Session ctor,
  model.cpp), so arm D never captures or replays.
- Capture log lines are emitted once per GDP layer by capture_gdp_graph
  (model.cpp): `halo mistral5: gdp graph capture <N>: layer <gdp_index>
  kv_fp8=<0|1> tc=<0|1>`; eager capture on the first eligible decode call logs
  kGdpLayers==32 lines (model.cpp).  The first decode window produces the
  first `T` line; the wall time from the `REUSED` line to the first `T` line
  is the capture row measured in arm 4.
- HALO_MISTRAL_TC switches the projection path in Session::init (model.cpp);
  it is part of the graph key and is verified in each run through the INFO
  line, the `HALO_MISTRAL_TC=1: prefill projections` log line, and the
  capture line's tc field.  HALO_MISTRAL_PROFILE disables graph eligibility
  (graph_plan_decision profiling), so this script refuses to run with it set.
- Engine logs are stderr (include/halo/log.hpp); stdout carries protocol
  lines only.  GPU idle checking assumes nvidia-smi's compute-apps list names
  every process that holds the card; kwin_wayland is the only allowed entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

GDP_LAYERS = 32
STEADY_START_TOKEN = 64   # 1-based, inclusive
STEADY_END_TOKEN = 256    # 1-based, inclusive
ALLOWED_GPU_PROCS = {"kwin_wayland"}
CAPTURE_RE = re.compile(r"gdp graph capture (\d+): layer (\d+) kv_fp8=(\d+) tc=(\d+)")
ERROR_LINE_RE = re.compile(r"^halo[^:]*: error: ")
CUDA_ERROR_RE = re.compile(
    r"(CUDA error|cudaError|illegal memory access|device-side assert|unspecified launch failure|misaligned address)",
    re.I,
)
DEFAULT_PROMPT_TEXT = (
    "Write a very long, detailed essay about the history of the printing press and its effect on "
    "European society. Include many paragraphs and specific names, dates and places. Continue for "
    "at least one thousand words."
)


class SetupError(RuntimeError):
    pass


class EngineError(RuntimeError):
    pass


class EvalError(RuntimeError):
    pass


# --------------------------------------------------------------------- GPU helpers

def _smi(argv: list[str], timeout: int = 20) -> str:
    try:
        p = subprocess.run(["nvidia-smi", *argv], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise SetupError("nvidia-smi is not installed") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise SetupError(f"nvidia-smi failed: {exc}") from exc
    if p.returncode != 0:
        raise SetupError(f"nvidia-smi {' '.join(argv)} exited {p.returncode}: {p.stderr.strip()}")
    return p.stdout


def gpu_idle_check(label: str) -> None:
    out = _smi(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    apps = []
    for raw in out.splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("no running"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or parts[0] == "[N/A]":
            continue
        name = parts[1]
        apps.append({"pid": parts[0], "name": name, "base": os.path.basename(name)})
    bad = [a for a in apps if a["base"] not in ALLOWED_GPU_PROCS]
    if bad:
        found = ", ".join(f"pid {a['pid']} {a['name']}" for a in apps)
        raise SetupError(
            f"{label}: GPU is not idle; only kwin_wayland may hold it, found: {found}"
        )


def gpu_mem_used_mib() -> int:
    out = _smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    vals = [int(x.strip()) for x in out.splitlines() if x.strip()]
    if not vals:
        raise SetupError("nvidia-smi returned no memory.used value")
    return vals[0]  # GPU 0, the engine's default device


def gpu_power_text() -> str:
    out = _smi(["--query-gpu=power.limit,power.draw", "--format=csv,noheader"]).strip()
    if not out:
        raise SetupError("nvidia-smi returned no power.limit,power.draw text")
    return out.replace("\n", "; ")


def parse_power_limit(text: str) -> float:
    first = text.split(";")[0].split(",")[0].strip()
    value = first.split()[0].strip()
    try:
        return float(value)
    except ValueError as exc:
        raise SetupError(f"cannot parse nvidia-smi power limit from {text!r}") from exc


def check_power_limit(arg_w: float | None) -> tuple[str, float]:
    text = gpu_power_text()
    live = parse_power_limit(text)
    if arg_w is not None and abs(live - arg_w) > 0.01:
        raise SetupError(
            f"--power-limit-w {arg_w:g} does not match nvidia-smi power.limit {live:.2f} W; "
            f"set it first with `nvidia-smi -pl {arg_w:g}` (this script records and checks the limit; it does not change it)"
        )
    return text, live


# --------------------------------------------------------------------- stream helpers

def token_sha256(ids: list[int]) -> str:
    return hashlib.sha256(",".join(str(int(x)) for x in ids).encode("ascii")).hexdigest()


def describe_diff(want: list[int], got: list[int]) -> str:
    n = min(len(want), len(got))
    at = next((i for i in range(n) if want[i] != got[i]), n)
    if at == n and len(want) == len(got):
        return "identical"
    return (
        f"first difference at token {at} (1-based {at + 1}): "
        f"reference[{at}:{at + 5}]={want[at:at + 5]} gained[{at}:{at + 5}]={got[at:at + 5]} "
        f"(lengths {len(want)} vs {len(got)})"
    )


def steady_ms_per_tok(times: list[float]) -> float | None:
    """ms/token over decoded tokens 64..256 (inclusive, 1-based): 192 intervals."""
    if len(times) < STEADY_END_TOKEN:
        return None
    i0 = STEADY_START_TOKEN - 1
    i1 = STEADY_END_TOKEN - 1
    span = i1 - i0
    if span <= 0:
        return None
    return (times[i1] - times[i0]) * 1000.0 / span


def parse_prompt_ids(text: str) -> list[int]:
    ids = []
    for part in text.replace(" ", ",").split(","):
        if not part.strip():
            continue
        try:
            ids.append(int(part.strip()))
        except ValueError as exc:
            raise ValueError(f"bad token id {part!r}") from exc
    if not ids:
        raise ValueError("the token id list is empty")
    return ids


def make_env(tc: int) -> dict[str, str]:
    env = os.environ.copy()
    env["HALO_MISTRAL_TC"] = "1" if tc else "0"
    for key in ("HALO_MISTRAL_PROFILE", "HALO_MISTRAL_PROFILE_ALL"):
        value = env.get(key)
        if value is not None and value.strip() not in ("", "0"):
            raise SetupError(
                f"{key}={value!r} is set; profiling disables the GDP graph arm "
                "(graph_plan_decision excludes profiling); unset it before running"
            )
    return env


def model_args(args: argparse.Namespace, arm: str) -> list[str]:
    out = [
        "--model", str(Path(args.model).resolve()),
        "--max-context", str(args.max_context),
        "--spec", "0",
        "--kv", args.kv,
        "--prompt-cache", "0",
    ]
    if arm == "D":
        out.append("--diag-no-gdp-graphs")
    return out


# --------------------------------------------------------------------- engine protocol

class Engine:
    """One `halocline --serve` child, driven over its stdin/stdout line protocol."""

    def __init__(self, run_id: str, engine_bin: str, args: list[str], env: dict[str, str],
                 out_dir: Path, prompt_text: str | None, prompt_ids: list[int] | None):
        self.run_id = run_id
        self.log_path = out_dir / f"{run_id}.engine.log"
        self.protocol_path = out_dir / f"{run_id}.protocol.log"
        self.cmd = [engine_bin, "--serve", *args]
        self.prompt_text = prompt_text
        self.prompt_ids = prompt_ids
        self.log_f = open(self.log_path, "w", encoding="utf-8")
        self.proto_f = open(self.protocol_path, "w", encoding="utf-8")
        self.proc: subprocess.Popen | None = None
        self.pre: list[str] = []
        self.info: list[str] = []
        self.ready_line: str | None = None
        self.context: int | None = None
        self.load_s: float | None = None
        self.t_spawn = time.monotonic()
        try:
            self.proc = subprocess.Popen(
                self.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log_f,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
            )
            while True:
                line = self.proc.stdout.readline()
                if line == "":
                    rc = self.proc.poll()
                    raise EngineError(
                        f"{run_id}: engine exited before READY (rc={rc}); see {self.log_path}"
                    )
                now = time.monotonic()
                s = line.rstrip("\n")
                self._proto(now - self.t_spawn, s)
                if s.startswith("INFO "):
                    self.info.append(s)
                elif s.startswith("ERR"):
                    raise EngineError(f"{run_id}: engine refused at startup: {s}")
                elif s.startswith("READY"):
                    self.ready_line = s
                    parts = s.split()
                    if len(parts) < 2:
                        raise EngineError(f"{run_id}: malformed READY line: {s}")
                    self.context = int(parts[1])
                    self.load_s = now - self.t_spawn
                    break
                else:
                    self.pre.append(s)
        except Exception:
            self.close()
            raise

    def _proto(self, elapsed_s: float, text: str) -> None:
        if self.proto_f is not None and not self.proto_f.closed:
            self.proto_f.write(f"{elapsed_s * 1000.0:12.3f}\t{text}\n")
            self.proto_f.flush()

    def _close_files(self) -> None:
        for f in (self.proto_f, self.log_f):
            if f is not None and not f.closed:
                try:
                    f.flush()
                    f.close()
                except OSError:
                    pass

    def request(self, max_new: int, label: str, stop_after: int | None = None) -> dict:
        """Send one greedy request and collect T lines, timings and DONE fields.

        `stop_after`: after this many T lines have arrived, send the protocol's STOP line.
        """
        if self.proc is None or self.proc.poll() is not None:
            raise EngineError(f"{self.run_id}: engine is not running for {label}")
        t_send = time.monotonic()
        try:
            if self.prompt_ids is not None:
                ids = ",".join(str(int(x)) for x in self.prompt_ids)
                self.proc.stdin.write(f"GEN {max_new} temperature=0 {ids}\n")
            else:
                assert self.prompt_text is not None
                payload = self.prompt_text
                nbytes = len(payload.encode("utf-8"))
                self.proc.stdin.write(f"GENT {max_new} temperature=0 {nbytes}\n")
                self.proc.stdin.write(payload)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise EngineError(f"{self.run_id}: cannot write the request ({label}): {exc}") from exc

        tokens: list[int] = []
        times: list[float] = []
        t_first: float | None = None
        t_reused: float | None = None
        resume: int | None = None
        reused_line: int | None = None
        stop_sent = False
        stop_sent_at = None

        while True:
            line = self.proc.stdout.readline()
            if line == "":
                rc = self.proc.poll()
                raise EngineError(
                    f"{self.run_id} ({label}): engine exited mid-request (rc={rc}); see {self.log_path}"
                )
            now = time.monotonic()
            s = line.rstrip("\n")
            self._proto(now - t_send, s)
            if s.startswith("T "):
                parts = s.split()
                if len(parts) < 2:
                    raise EngineError(f"{self.run_id}: malformed T line: {s}")
                tokens.append(int(parts[1]))
                times.append(now)
                if t_first is None:
                    t_first = now
                if stop_after is not None and not stop_sent and len(tokens) >= stop_after:
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except (BrokenPipeError, OSError) as exc:
                        raise EngineError(
                            f"{self.run_id} ({label}): cannot send STOP: {exc}; see {self.log_path}"
                        ) from exc
                    stop_sent = True
                    stop_sent_at = len(tokens)
            elif s.startswith("DONE"):
                f = s.split()
                if len(f) < 16:
                    raise EngineError(f"{self.run_id}: short DONE line: {s}")
                generated = int(f[1])
                if generated != len(tokens):
                    raise EngineError(
                        f"{self.run_id} ({label}): DONE generated {generated} but {len(tokens)} T lines arrived"
                    )
                if resume is None or reused_line is None:
                    raise EvalError(
                        f"{self.run_id} ({label}): missing RESUME/REUSED line (resume={resume}, reused={reused_line}); "
                        "the fresh-session check needs both"
                    )
                if resume != 0 or reused_line != 0 or int(f[8]) != 0:
                    raise EvalError(
                        f"{self.run_id} ({label}): expected a fresh session at position 0 "
                        f"(--prompt-cache 0), got RESUME {resume}, REUSED {reused_line}, DONE reused {f[8]}"
                    )
                first_token_ms = (t_first - t_send) * 1000.0 if t_first is not None else None
                first_decode_ms = (
                    (t_first - t_reused) * 1000.0 if t_first is not None and t_reused is not None else None
                )
                return {
                    "tokens": tokens,
                    "times": times,
                    "generated": generated,
                    "prompt_n": int(f[2]),
                    "prompt_ms": float(f[3]),
                    "decode_ms": float(f[4]),
                    "finish": f[5],
                    "draft_accepted": int(f[6]),
                    "draft_offered": int(f[7]),
                    "reused": int(f[8]),
                    "resume": resume,
                    "reused_line": reused_line,
                    "first_token_ms": first_token_ms,
                    "first_decode_ms": first_decode_ms,
                    "steady_ms_per_tok": steady_ms_per_tok(times),
                    "stop_sent": stop_sent,
                    "stop_after": stop_after,
                    "stop_sent_at_token": stop_sent_at,
                }
            elif s.startswith("ERR"):
                raise EngineError(f"{self.run_id} ({label}): engine error: {s}")
            elif s.startswith("RESUME "):
                try:
                    resume = int(s.split()[1])
                except (IndexError, ValueError) as exc:
                    raise EngineError(f"{self.run_id}: malformed RESUME line: {s}") from exc
            elif s.startswith("REUSED "):
                try:
                    reused_line = int(s.split()[1])
                except (IndexError, ValueError) as exc:
                    raise EngineError(f"{self.run_id}: malformed REUSED line: {s}") from exc
                t_reused = now
            # PT/PP/PL/CONV/P lines are logged and ignored for the token stream.

    def stop_clean(self) -> None:
        """Send QUIT and require a zero exit code."""
        if self.proc is None:
            return
        proc = self.proc
        self.proc = None
        rc = None
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    rc = proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise EngineError(
                        f"{self.run_id}: engine did not exit after QUIT; killed; see {self.log_path}"
                    )
            else:
                rc = proc.returncode
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except OSError:
                pass
            self._close_files()
        if rc != 0:
            raise EngineError(f"{self.run_id}: engine exit code {rc}; see {self.log_path}")

    def close(self) -> None:
        """Cleanup path: QUIT with a short wait, then kill.  Never raises."""
        if self.proc is None:
            self._close_files()
            return
        proc = self.proc
        self.proc = None
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        except Exception:  # noqa: BLE001 - cleanup must not mask the original error
            try:
                proc.kill()
                proc.wait()
            except Exception:  # noqa: BLE001
                pass
        finally:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except OSError:
                pass
            self._close_files()


@contextmanager
def engine_session(run_id: str, tc: int, arm: str, args: argparse.Namespace, out_dir: Path,
                   prompt_text: str | None, prompt_ids: list[int] | None):
    env = make_env(tc)
    gpu_idle_check(run_id)
    mem_before = gpu_mem_used_mib()
    power_before, limit = check_power_limit(args.power_limit_w)
    eng = Engine(
        run_id,
        str(args.engine),
        model_args(args, arm),
        env,
        out_dir,
        prompt_text,
        prompt_ids,
    )
    try:
        mem_ready = gpu_mem_used_mib()
        power_ready = gpu_power_text()
        meta = {
            "run_id": run_id,
            "arm": arm,
            "tc": int(tc),
            "kv_fp8": args.kv == "fp8",
            "argv": eng.cmd,
            "env": {"HALO_MISTRAL_TC": "1" if tc else "0"},
            "load_s": eng.load_s,
            "info_lines": eng.info,
            "pre_lines": eng.pre,
            "engine_log": str(eng.log_path),
            "protocol_log": str(eng.protocol_path),
            "mem_before_start_mib": mem_before,
            "mem_after_ready_mib": mem_ready,
            "power_text_before": power_before,
            "power_text_after_ready": power_ready,
            "power_limit_w_live": limit,
        }
        yield eng, meta
    finally:
        eng.close()


def analyze_engine_log(path: Path, run_id: str, arm: str, tc: int, kv_fp8: bool,
                       info_lines: list[str]) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    errs = [l for l in text.splitlines() if ERROR_LINE_RE.match(l)]
    if errs:
        raise EvalError(f"{run_id}: engine log has an error line: {errs[0]} (log {path})")
    cuda_bad = [l for l in text.splitlines() if CUDA_ERROR_RE.search(l)]
    if cuda_bad:
        raise EvalError(f"{run_id}: engine log has a CUDA error pattern: {cuda_bad[0]} (log {path})")

    info_join = " ".join(info_lines)
    m = re.search(r"(?:^|\s)kv=([A-Za-z0-9]+)", info_join)
    if not m:
        raise EvalError(f"{run_id}: INFO line has no kv= field: {info_join!r}")
    if (m.group(1) == "fp8") != kv_fp8:
        raise EvalError(f"{run_id}: INFO kv={m.group(1)} does not match --kv ({'fp8' if kv_fp8 else 'bf16'})")
    if ("proj=bf16-tc" in info_join) != bool(tc):
        raise EvalError(f"{run_id}: INFO proj=bf16-tc presence does not match HALO_MISTRAL_TC={tc}")
    tc_log = "HALO_MISTRAL_TC=1: prefill projections" in text
    if tc_log != bool(tc):
        raise EvalError(f"{run_id}: engine log HALO_MISTRAL_TC=1 line presence does not match tc={tc}")

    caps = [
        (int(a), int(b), int(c), int(d))
        for a, b, c, d in CAPTURE_RE.findall(text)
    ]
    if "gdp graph capture failed" in text:
        raise EvalError(f"{run_id}: engine log reports a failed GDP graph capture (log {path})")
    if arm == "D":
        if caps:
            raise EvalError(f"{run_id}: D arm logged {len(caps)} gdp graph capture lines; expected none (log {path})")
    else:
        if len(caps) != GDP_LAYERS:
            raise EvalError(
                f"{run_id}: G arm logged {len(caps)} gdp graph capture lines; expected {GDP_LAYERS} "
                f"for one capture pass over the GDP layers (log {path})"
            )
        layers = sorted(c[1] for c in caps)
        if layers != list(range(GDP_LAYERS)):
            raise EvalError(f"{run_id}: capture layers {layers} are not exactly 0..{GDP_LAYERS - 1}")
        numbers = sorted(c[0] for c in caps)
        if numbers != list(range(1, GDP_LAYERS + 1)):
            raise EvalError(f"{run_id}: capture numbers {numbers} are not exactly 1..{GDP_LAYERS}")
        for num, layer, kv, tcv in caps:
            if bool(kv) != kv_fp8:
                raise EvalError(
                    f"{run_id}: capture line {num} layer {layer} has kv_fp8={kv}, expected {int(kv_fp8)}"
                )
            if bool(tcv) != bool(tc):
                raise EvalError(
                    f"{run_id}: capture line {num} layer {layer} has tc={tcv}, expected {int(bool(tc))}"
                )
    return {
        "capture_count": len(caps),
        "capture_layers": [c[1] for c in caps],
        "capture_numbers": [c[0] for c in caps],
        "capture_kv_fp8_values": sorted({c[2] for c in caps}),
        "capture_tc_values": sorted({c[3] for c in caps}),
    }


def finish_meta(meta: dict, args: argparse.Namespace) -> None:
    meta["captures"] = analyze_engine_log(
        Path(meta["engine_log"]),
        meta["run_id"],
        meta["arm"],
        meta["tc"],
        meta["kv_fp8"],
        meta["info_lines"],
    )


def make_request_record(res: dict, include_tokens: bool) -> dict:
    rec = {
        "token_count": len(res["tokens"]),
        "token_sha256": token_sha256(res["tokens"]),
        "finish": res["finish"],
        "prompt_n": res["prompt_n"],
        "prompt_ms": res["prompt_ms"],
        "decode_ms": res["decode_ms"],
        "reused_done": res["reused"],
        "resume_line": res["resume"],
        "reused_line": res["reused_line"],
        "first_token_ms": res["first_token_ms"],
        "first_decode_ms": res["first_decode_ms"],
        "steady_ms_per_tok": res["steady_ms_per_tok"],
        "drafts_accepted": res["draft_accepted"],
        "drafts_offered": res["draft_offered"],
        "stop_sent": res["stop_sent"],
        "stop_sent_at_token": res["stop_sent_at_token"],
    }
    if include_tokens:
        rec["tokens"] = res["tokens"]
    return rec


def full_request_run(run_id: str, tc: int, arm: str, args: argparse.Namespace, out_dir: Path,
                     prompt_text: str | None, prompt_ids: list[int] | None, max_new: int,
                     include_tokens: bool) -> tuple[dict, dict]:
    with engine_session(run_id, tc, arm, args, out_dir, prompt_text, prompt_ids) as (eng, meta):
        res = eng.request(max_new, label="request")
        meta["mem_after_request_mib"] = gpu_mem_used_mib()
        meta["power_text_after_request"] = gpu_power_text()
        eng.stop_clean()
    finish_meta(meta, args)
    rec = {"meta": meta, "request": make_request_record(res, include_tokens)}
    return rec, res


# --------------------------------------------------------------------- output rendering

def _f(value, nd: int = 3) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{nd}f}"
    return ""


def render_results_md(summary: dict) -> str:
    lines: list[str] = []
    lines.append("# GDP single-token graph replay: generated results table")
    lines.append("")
    lines.append(f"- status: {summary.get('status')}")
    if summary.get("error"):
        lines.append(f"- error: {summary['error']}")
    lines.append(f"- engine: `{summary.get('engine')}`")
    lines.append(f"- model: `{summary.get('model')}`")
    lines.append(f"- kv: {summary.get('kv')} (kv_fp8={1 if summary.get('kv_fp8') else 0})")
    lines.append(
        f"- tokens: {summary.get('tokens')}, pairs: {summary.get('pairs')}, max_context: {summary.get('max_context')}"
    )
    prompt = summary.get("prompt") or {}
    if prompt.get("mode") == "text":
        lines.append(f"- prompt text: `{prompt.get('text')}`")
    elif prompt.get("mode") == "ids":
        lines.append(f"- prompt ids: {len(prompt.get('ids') or [])} tokens")
    lines.append(
        f"- power limit (W): arg={summary.get('power_limit_w_arg')} "
        f"live_initial={summary.get('power_limit_w_live_initial')}"
    )
    lines.append("")
    lines.append("| Arm | TC | kv_fp8 | power limit (W) | tokens equal | ms/tok D | ms/tok G | capture cost (ms) | graph memory (MiB) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    configs = summary.get("configs") or {}
    for tag in ("tc0", "tc1"):
        cfg = configs.get(tag) or {}
        if not cfg:
            continue
        tc = cfg.get("tc", tag[2:])
        kv = 1 if cfg.get("kv_fp8", summary.get("kv_fp8")) else 0
        pw = cfg.get("power_limit_w")
        if pw is None:
            pw = summary.get("power_limit_w_live_initial")
        pws = _f(pw, 2)

        a1 = cfg.get("arm1")
        te1 = "pending"
        if a1:
            te1 = ("yes" if a1.get("tokens_equal") else "no") + f" ({a1.get('token_count')} tokens, {a1.get('finish')})"
        lines.append(f"| 1 greedy | {tc} | {kv} | {pws} | {te1} | | | | |")

        a2 = cfg.get("arm2")
        te2 = "pending"
        if a2:
            ok = all((a2.get(arm) or {}).get("tokens_equal") for arm in ("D", "G"))
            te2 = "yes (mid-stream STOP reset + fresh process)" if ok else "no"
        lines.append(f"| 2 reset | {tc} | {kv} | {pws} | {te2} | | | | |")

        a3 = cfg.get("arm3")
        ds = gs = "pending"
        if a3:
            d = a3.get("D_pair_median_of_medians")
            g = a3.get("G_pair_median_of_medians")
            ds = _f(d, 3) if d is not None else ""
            gs = _f(g, 3) if g is not None else ""
        lines.append(f"| 3 steady | {tc} | {kv} | {pws} | | {ds} | {gs} | | |")

        a4 = cfg.get("arm4")
        cs = "pending"
        if a4:
            cc = a4.get("G_first_decode_minus_steady_ms")
            cs = _f(cc, 3) if cc is not None else ""
        lines.append(f"| 4 capture | {tc} | {kv} | {pws} | | | | {cs} | |")

        a5 = cfg.get("arm5")
        gs2 = "pending"
        if a5:
            gm = a5.get("graph_memory_g_minus_d_mib")
            gs2 = _f(gm, 1) if gm is not None else ""
        lines.append(f"| 5 memory | {tc} | {kv} | {pws} | | | | | {gs2} |")
    lines.append("")
    lines.append(
        "Steady-state numbers are the median of the per-pair medians (D G G D; 2 runs per arm per pair), "
        "ms/token over decoded tokens 64..256.  Capture cost is the G arm first-decode median (REUSED line to "
        "first T line) minus the G steady-state median.  Graph memory is the G arm (after captures - after READY) "
        "minus the D arm (after captures - after READY).  Raw values only; no speedup is computed or claimed."
    )
    lines.append("")

    # Pair medians and per-run detail for arm 3 / arm 4.
    lines.append("## Arm 3 pair medians (ms/token, tokens 64..256)")
    lines.append("")
    lines.append("| TC | pair | order | D run ms/tok | D median | G run ms/tok | G median |")
    lines.append("|---|---|---|---|---|---|---|")
    for tag in ("tc0", "tc1"):
        cfg = configs.get(tag) or {}
        a3 = cfg.get("arm3")
        if not a3:
            continue
        for p in a3.get("pairs", []):
            dv = ", ".join(_f(x, 3) for x in p.get("D_run_ms_per_tok", []))
            gv = ", ".join(_f(x, 3) for x in p.get("G_run_ms_per_tok", []))
            lines.append(
                f"| {cfg.get('tc')} | {p.get('pair')} | {' '.join(p.get('order', []))} | {dv} | "
                f"{_f(p.get('D_ms_per_tok_median'), 3)} | {gv} | {_f(p.get('G_ms_per_tok_median'), 3)} |"
            )
    lines.append("")

    lines.append("## Arm 3/4 per-run detail")
    lines.append("")
    lines.append("| TC | run | arm | tokens | ms/tok 64..256 | first decode ms | capture lines | mem before/READY/after (MiB) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tag in ("tc0", "tc1"):
        cfg = configs.get(tag) or {}
        a3 = cfg.get("arm3")
        if not a3:
            continue
        for rec in a3.get("runs", []):
            meta = rec.get("meta", {})
            req = rec.get("request", {})
            mem = (
                f"{meta.get('mem_before_start_mib')}/{meta.get('mem_after_ready_mib')}/"
                f"{meta.get('mem_after_request_mib')}"
            )
            lines.append(
                f"| {meta.get('tc')} | {meta.get('run_id')} | {meta.get('arm')} | {req.get('token_count')} | "
                f"{_f(req.get('steady_ms_per_tok'), 3)} | {_f(req.get('first_decode_ms'), 2)} | "
                f"{(meta.get('captures') or {}).get('capture_count')} | {mem} |"
            )
    lines.append("")

    lines.append("## Arm 4 capture counts and cost")
    lines.append("")
    for tag in ("tc0", "tc1"):
        cfg = configs.get(tag) or {}
        a4 = cfg.get("arm4")
        if not a4:
            continue
        lines.append(f"- {tag}: capture lines G={a4.get('capture_lines_G_per_run')}, D={a4.get('capture_lines_D_per_run')}")
        lines.append(
            f"  first_decode_ms median G={_f(a4.get('G_first_decode_ms_median'), 3)}, "
            f"D={_f(a4.get('D_first_decode_ms_median'), 3)}; steady ms/tok median "
            f"G={_f(a4.get('G_steady_ms_per_tok_median'), 3)}, D={_f(a4.get('D_steady_ms_per_tok_median'), 3)}"
        )
        lines.append(
            f"  G first_decode minus steady (capture cost)={_f(a4.get('G_first_decode_minus_steady_ms'), 3)} ms; "
            f"D control={_f(a4.get('D_first_decode_minus_steady_ms'), 3)} ms"
        )
    lines.append("")

    lines.append("## Arm 5 graph memory (MiB)")
    lines.append("")
    lines.append("| TC | arm | before start | after READY | after captures | READY-before | captures-READY | power limit/draw |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tag in ("tc0", "tc1"):
        cfg = configs.get(tag) or {}
        a5 = cfg.get("arm5")
        if not a5:
            continue
        for arm in ("D", "G"):
            rec = a5.get(arm) or {}
            meta = rec.get("meta", {})
            lines.append(
                f"| {meta.get('tc')} | {arm} | {meta.get('mem_before_start_mib')} | "
                f"{meta.get('mem_after_ready_mib')} | {meta.get('mem_after_captures_mib')} | "
                f"{_f(rec.get('delta_after_ready_mib'), 1)} | {_f(rec.get('delta_after_captures_mib'), 1)} | "
                f"`{meta.get('power_text_before')}` / `{meta.get('power_text_after_captures')}` |"
            )
    lines.append("")
    lines.append("Generated by run_gdp_graph_eval.py.  Raw logs are in the same directory.")
    lines.append("")
    return "\n".join(lines)


def write_outputs(summary: dict, out_dir: Path) -> None:
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(render_results_md(summary), encoding="utf-8")


# --------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--engine", required=True, help="halocline engine binary")
    ap.add_argument("--model", required=True, help="mistral5 .halo pack")
    ap.add_argument("--tokens", "--steps", dest="tokens", type=int, default=256,
                    help="decoded tokens per request (default 256; must be >= 256 for the 64..256 window)")
    ap.add_argument("--pairs", type=int, default=3, help="ABBA pairs per TC configuration (default 3)")
    ap.add_argument("--out", required=True, help="fresh output directory for logs, summary.json and README.md")
    ap.add_argument("--power-limit-w", type=float, default=None,
                    help="recorded power limit in W; checked against nvidia-smi, not changed")
    ap.add_argument("--max-context", type=int, default=8192, help="engine --max-context (default 8192)")
    ap.add_argument("--kv", choices=("bf16", "fp8"), default="bf16",
                    help="engine --kv value; recorded as kv_fp8 (default bf16)")
    ap.add_argument("--prompt-text", default=None, help="prompt text sent with GENT (default: built-in long prompt)")
    ap.add_argument("--prompt-ids", default=None, help="comma-separated prompt token ids sent with GEN")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)

    if a.tokens < STEADY_END_TOKEN:
        ap.error(f"--tokens must be >= {STEADY_END_TOKEN} for the tokens 64..256 steady-state window")
    if a.pairs < 1:
        ap.error("--pairs must be >= 1")
    if a.max_context <= a.tokens:
        ap.error("--max-context must be larger than --tokens")
    if a.prompt_text is not None and a.prompt_ids is not None:
        ap.error("use --prompt-text or --prompt-ids, not both")
    prompt_ids = None
    prompt_text = None
    if a.prompt_ids is not None:
        try:
            prompt_ids = parse_prompt_ids(a.prompt_ids)
        except ValueError as exc:
            ap.error(f"--prompt-ids: {exc}")
    else:
        prompt_text = a.prompt_text if a.prompt_text is not None else DEFAULT_PROMPT_TEXT
        if not prompt_text:
            ap.error("the prompt text is empty")

    engine_path = Path(a.engine)
    if not engine_path.is_file() or not os.access(engine_path, os.X_OK):
        print(f"run_gdp_graph_eval: --engine {a.engine!r} is not an executable file", file=sys.stderr)
        return 2
    model_path = Path(a.model)
    if not model_path.is_file():
        print(f"run_gdp_graph_eval: --model {a.model!r} is not a file", file=sys.stderr)
        return 2

    out_dir = Path(a.out)
    if out_dir.exists():
        if not out_dir.is_dir():
            print(f"run_gdp_graph_eval: --out {a.out!r} exists and is not a directory", file=sys.stderr)
            return 2
        if any(out_dir.iterdir()):
            print(f"run_gdp_graph_eval: --out {a.out!r} is not empty; use a fresh directory", file=sys.stderr)
            return 2
    else:
        out_dir.mkdir(parents=True)

    summary = {
        "script": "run_gdp_graph_eval.py",
        "status": "running",
        "error": None,
        "engine": str(engine_path.resolve()),
        "model": str(model_path.resolve()),
        "kv": a.kv,
        "kv_fp8": a.kv == "fp8",
        "tokens": a.tokens,
        "pairs": a.pairs,
        "max_context": a.max_context,
        "power_limit_w_arg": a.power_limit_w,
        "power_limit_text_initial": None,
        "power_limit_w_live_initial": None,
        "steady_window_tokens": [STEADY_START_TOKEN, STEADY_END_TOKEN],
        "prompt": (
            {"mode": "ids", "ids": prompt_ids}
            if prompt_ids is not None
            else {"mode": "text", "text": prompt_text}
        ),
        "configs": {"tc0": {}, "tc1": {}},
    }

    try:
        ptext, plimit = check_power_limit(a.power_limit_w)
        a.power_limit_w = plimit
        summary["power_limit_text_initial"] = ptext
        summary["power_limit_w_live_initial"] = plimit
        reference: dict[int, list[int]] = {}

        for tc in (0, 1):
            tag = f"tc{tc}"
            cfg = summary["configs"][tag]
            cfg["tc"] = tc
            cfg["kv_fp8"] = a.kv == "fp8"

            print(f"[{tag}] arm 1: greedy-token equality D vs G", flush=True)
            rec_d, res_d = full_request_run(
                f"{tag}_a1_D", tc, "D", a, out_dir, prompt_text, prompt_ids, a.tokens, include_tokens=True
            )
            rec_g, res_g = full_request_run(
                f"{tag}_a1_G", tc, "G", a, out_dir, prompt_text, prompt_ids, a.tokens, include_tokens=True
            )
            if res_d["prompt_n"] != res_g["prompt_n"]:
                raise EvalError(
                    f"{tag}: arm 1 prompt length differs: D {res_d['prompt_n']} vs G {res_g['prompt_n']}"
                )
            if res_d["tokens"] != res_g["tokens"]:
                raise EvalError(
                    f"{tag}: arm 1 greedy token divergence D vs G: {describe_diff(res_d['tokens'], res_g['tokens'])}"
                )
            if res_d["finish"] != res_g["finish"]:
                raise EvalError(
                    f"{tag}: arm 1 finish differs: D {res_d['finish']} vs G {res_g['finish']}"
                )
            if not res_d["tokens"]:
                raise EvalError(f"{tag}: arm 1 decoded no tokens")
            cfg["power_limit_w"] = rec_d["meta"]["power_limit_w_live"]
            cfg["arm1"] = {
                "tokens_equal": True,
                "token_count": len(res_d["tokens"]),
                "finish": res_d["finish"],
                "prompt_n": res_d["prompt_n"],
                "D": rec_d,
                "G": rec_g,
            }
            reference[tc] = res_d["tokens"]
            write_outputs(summary, out_dir)
            print(
                f"[{tag}] arm 1: identical ({len(res_d['tokens'])} tokens, finish={res_d['finish']}, "
                f"captures G={rec_g['meta']['captures']['capture_count']} "
                f"D={rec_d['meta']['captures']['capture_count']})",
                flush=True,
            )
            if len(res_d["tokens"]) < STEADY_END_TOKEN:
                raise EvalError(
                    f"{tag}: arm 1 produced only {len(res_d['tokens'])} tokens; the protocol needs at least "
                    f"{STEADY_END_TOKEN} for tokens 64..256 (use a longer --prompt-text or --prompt-ids)"
                )

            # --------------------------------------------------------------- arm 2
            print(f"[{tag}] arm 2: mid-stream STOP reset and fresh-session restart", flush=True)
            reset_after = max(8, min(a.tokens - 1, a.tokens // 4))
            arm2 = {}
            for arm in ("G", "D"):
                rid1 = f"{tag}_a2_{arm}_p1"
                with engine_session(rid1, tc, arm, a, out_dir, prompt_text, prompt_ids) as (eng, meta):
                    full1 = eng.request(a.tokens, label="full")
                    if full1["tokens"] != reference[tc]:
                        raise EvalError(
                            f"{rid1}: fresh-session stream differs from arm 1 D: "
                            f"{describe_diff(reference[tc], full1['tokens'])}"
                        )
                    mid = eng.request(a.tokens, label="mid_stream_cancel", stop_after=reset_after)
                    if not mid["stop_sent"]:
                        raise EvalError(f"{rid1}: STOP was not sent after {reset_after} tokens")
                    if mid["finish"] != "cancel":
                        raise EvalError(
                            f"{rid1}: STOP did not cancel the request; DONE finish={mid['finish']} "
                            f"after {len(mid['tokens'])} tokens"
                        )
                    if len(mid["tokens"]) > len(reference[tc]) or mid["tokens"] != reference[tc][:len(mid["tokens"])]:
                        raise EvalError(
                            f"{rid1}: cancelled mid-stream tokens differ from the arm 1 D prefix: "
                            f"{describe_diff(reference[tc][:len(mid['tokens'])], mid['tokens'])}"
                        )
                    fresh = eng.request(a.tokens, label="fresh_after_reset")
                    if fresh["tokens"] != reference[tc]:
                        raise EvalError(
                            f"{rid1}: stream after mid-stream reset differs from arm 1 D: "
                            f"{describe_diff(reference[tc], fresh['tokens'])}"
                        )
                    eng.stop_clean()
                finish_meta(meta, a)

                rid2 = f"{tag}_a2_{arm}_p2"
                with engine_session(rid2, tc, arm, a, out_dir, prompt_text, prompt_ids) as (eng, meta2):
                    restart = eng.request(a.tokens, label="fresh_process_restart")
                    if restart["tokens"] != reference[tc]:
                        raise EvalError(
                            f"{rid2}: fresh-process stream differs from arm 1 D: "
                            f"{describe_diff(reference[tc], restart['tokens'])}"
                        )
                    eng.stop_clean()
                finish_meta(meta2, a)
                arm2[arm] = {
                    "tokens_equal": True,
                    "reset_after_token": reset_after,
                    "process1": {
                        "meta": meta,
                        "requests": {
                            "full": make_request_record(full1, True),
                            "mid_stream_cancel": make_request_record(mid, True),
                            "fresh_after_reset": make_request_record(fresh, True),
                        },
                        "cancelled_prefix_ok": True,
                        "fresh_after_reset_equal": True,
                    },
                    "process2_restart": {
                        "meta": meta2,
                        "request": make_request_record(restart, True),
                        "equal": True,
                    },
                }
                cfg["arm2"] = arm2
                write_outputs(summary, out_dir)
                print(
                    f"[{tag}] arm 2 {arm}: STOP cancel at {len(mid['tokens'])} tokens, "
                    f"fresh-after-reset identical, fresh-process identical, captures "
                    f"p1={meta['captures']['capture_count']} p2={meta2['captures']['capture_count']}",
                    flush=True,
                )
            cfg["arm2"] = arm2

            # --------------------------------------------------------------- arm 3
            print(f"[{tag}] arm 3: steady-state latency ({a.pairs} pair(s), order D G G D)", flush=True)
            runs_all: list[dict] = []
            pairs: list[dict] = []
            for pi in range(1, a.pairs + 1):
                pair_runs: list[dict] = []
                for pos, arm in enumerate(("D", "G", "G", "D")):
                    rid = f"{tag}_a3_p{pi}_{pos}_{arm}"
                    rec, res = full_request_run(
                        rid, tc, arm, a, out_dir, prompt_text, prompt_ids, a.tokens, include_tokens=False
                    )
                    if res["tokens"] != reference[tc]:
                        raise EvalError(
                            f"{rid}: token stream differs from arm 1 D reference: "
                            f"{describe_diff(reference[tc], res['tokens'])}"
                        )
                    if res["steady_ms_per_tok"] is None:
                        raise EvalError(
                            f"{rid}: only {len(res['tokens'])} tokens decoded; the steady-state window needs "
                            f"tokens {STEADY_START_TOKEN}..{STEADY_END_TOKEN}"
                        )
                    pair_runs.append(rec)
                    runs_all.append(rec)
                    print(
                        f"[{tag}] {rid}: {len(res['tokens'])} tok, "
                        f"{res['steady_ms_per_tok']:.3f} ms/tok, first_decode "
                        f"{res['first_decode_ms']:.2f} ms, captures "
                        f"{rec['meta']['captures']['capture_count']}",
                        flush=True,
                    )
                    write_outputs(summary, out_dir)
                dv = [r["request"]["steady_ms_per_tok"] for r in pair_runs if r["meta"]["arm"] == "D"]
                gv = [r["request"]["steady_ms_per_tok"] for r in pair_runs if r["meta"]["arm"] == "G"]
                pairs.append({
                    "pair": pi,
                    "order": ["D", "G", "G", "D"],
                    "run_ids": [r["meta"]["run_id"] for r in pair_runs],
                    "D_run_ms_per_tok": dv,
                    "G_run_ms_per_tok": gv,
                    "D_ms_per_tok_median": statistics.median(dv),
                    "G_ms_per_tok_median": statistics.median(gv),
                })
            d_all = [r["request"]["steady_ms_per_tok"] for r in runs_all if r["meta"]["arm"] == "D"]
            g_all = [r["request"]["steady_ms_per_tok"] for r in runs_all if r["meta"]["arm"] == "G"]
            pair_d = [p["D_ms_per_tok_median"] for p in pairs]
            pair_g = [p["G_ms_per_tok_median"] for p in pairs]
            cfg["arm3"] = {
                "pair_order": "D G G D",
                "steady_window_tokens": [STEADY_START_TOKEN, STEADY_END_TOKEN],
                "runs": runs_all,
                "pairs": pairs,
                "D_runs_ms_per_tok": d_all,
                "G_runs_ms_per_tok": g_all,
                "D_pair_medians_ms_per_tok": pair_d,
                "G_pair_medians_ms_per_tok": pair_g,
                "D_ms_per_tok_median": statistics.median(d_all),
                "G_ms_per_tok_median": statistics.median(g_all),
                "D_pair_median_of_medians": statistics.median(pair_d),
                "G_pair_median_of_medians": statistics.median(pair_g),
            }

            # --------------------------------------------------------------- arm 4
            g_runs = [r for r in runs_all if r["meta"]["arm"] == "G"]
            d_runs = [r for r in runs_all if r["meta"]["arm"] == "D"]
            steady_g = statistics.median(r["request"]["steady_ms_per_tok"] for r in g_runs)
            steady_d = statistics.median(r["request"]["steady_ms_per_tok"] for r in d_runs)
            first_g = statistics.median(r["request"]["first_decode_ms"] for r in g_runs)
            first_d = statistics.median(r["request"]["first_decode_ms"] for r in d_runs)
            excess_g = [r["request"]["first_decode_ms"] - r["request"]["steady_ms_per_tok"] for r in g_runs]
            excess_d = [r["request"]["first_decode_ms"] - r["request"]["steady_ms_per_tok"] for r in d_runs]
            cfg["arm4"] = {
                "expected_capture_lines": GDP_LAYERS,
                "capture_lines_G_per_run": {
                    r["meta"]["run_id"]: r["meta"]["captures"]["capture_count"] for r in g_runs
                },
                "capture_lines_D_per_run": {
                    r["meta"]["run_id"]: r["meta"]["captures"]["capture_count"] for r in d_runs
                },
                "all_G_capture_32": all(
                    r["meta"]["captures"]["capture_count"] == GDP_LAYERS for r in g_runs
                ),
                "all_D_capture_0": all(
                    r["meta"]["captures"]["capture_count"] == 0 for r in d_runs
                ),
                "G_steady_ms_per_tok_median": steady_g,
                "G_first_decode_ms_median": first_g,
                "G_first_decode_minus_steady_ms": first_g - steady_g,
                "G_excess_ms_per_run": excess_g,
                "G_excess_ms_median": statistics.median(excess_g),
                "D_steady_ms_per_tok_median": steady_d,
                "D_first_decode_ms_median": first_d,
                "D_first_decode_minus_steady_ms": first_d - steady_d,
                "D_excess_ms_per_run": excess_d,
                "D_excess_ms_median": statistics.median(excess_d),
                "capture_cost_definition": (
                    "G first_decode_ms median (REUSED line to first T line, the capture row) minus G "
                    "steady-state ms/tok median (tokens 64..256); D is the no-capture control"
                ),
            }
            write_outputs(summary, out_dir)

            # --------------------------------------------------------------- arm 5
            print(f"[{tag}] arm 5: graph memory before / after READY / after captures", flush=True)
            mem5: dict[str, dict] = {}
            for arm in ("D", "G"):
                rid = f"{tag}_a5_{arm}"
                with engine_session(rid, tc, arm, a, out_dir, prompt_text, prompt_ids) as (eng, meta):
                    res = eng.request(1, label="capture_probe")
                    if len(res["tokens"]) != 1:
                        raise EvalError(
                            f"{rid}: capture probe generated {len(res['tokens'])} tokens, expected 1"
                        )
                    meta["mem_after_captures_mib"] = gpu_mem_used_mib()
                    meta["power_text_after_captures"] = gpu_power_text()
                    eng.stop_clean()
                finish_meta(meta, a)
                rec = {"meta": meta, "request": make_request_record(res, True)}
                rec["delta_after_ready_mib"] = meta["mem_after_ready_mib"] - meta["mem_before_start_mib"]
                rec["delta_after_captures_mib"] = (
                    meta["mem_after_captures_mib"] - meta["mem_after_ready_mib"]
                )
                mem5[arm] = rec
                print(
                    f"[{tag}] arm 5 {arm}: mem {meta['mem_before_start_mib']} -> "
                    f"{meta['mem_after_ready_mib']} -> {meta['mem_after_captures_mib']} MiB, captures "
                    f"{meta['captures']['capture_count']}",
                    flush=True,
                )
            cfg["arm5"] = {
                "D": mem5["D"],
                "G": mem5["G"],
                "D_delta_after_captures_mib": mem5["D"]["delta_after_captures_mib"],
                "G_delta_after_captures_mib": mem5["G"]["delta_after_captures_mib"],
                "graph_memory_g_minus_d_mib": (
                    mem5["G"]["delta_after_captures_mib"] - mem5["D"]["delta_after_captures_mib"]
                ),
            }
            write_outputs(summary, out_dir)

        summary["status"] = "pass"
        write_outputs(summary, out_dir)
        print(
            f"DONE: all checks passed; raw logs, summary.json and README.md are in {out_dir}. "
            "No speedup is computed or claimed.",
            flush=True,
        )
        return 0
    except SetupError as exc:
        summary["status"] = "setup_error"
        summary["error"] = str(exc)
        write_outputs(summary, out_dir)
        print(f"run_gdp_graph_eval: setup error: {exc}", file=sys.stderr)
        return 2
    except EngineError as exc:
        summary["status"] = "engine_error"
        summary["error"] = str(exc)
        write_outputs(summary, out_dir)
        print(f"run_gdp_graph_eval: engine error: {exc}", file=sys.stderr)
        return 2
    except EvalError as exc:
        summary["status"] = "check_failed"
        summary["error"] = str(exc)
        write_outputs(summary, out_dir)
        print(f"run_gdp_graph_eval: CHECK FAILED: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
        summary["error"] = "interrupted by user"
        write_outputs(summary, out_dir)
        print("run_gdp_graph_eval: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        try:
            write_outputs(summary, out_dir)
        except Exception:  # noqa: BLE001
            pass
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
