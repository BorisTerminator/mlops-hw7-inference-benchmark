"""Reproduce the two Windows CPU inference series using llama-server b12921."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
from statistics import mean, median
import subprocess
from threading import Barrier, Event, Thread
from time import perf_counter, sleep


MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
WEIGHT_QUANT = "Q4_K_M"
MODEL_SHA256 = "8030f04528538d47bda434f6f0bdf3952c40a58123e4d5e755332f23731a8684"
MODEL_REVISION = "476854d00ede130660aba430d15f9347ad2e7d0e"
ENGINE_TAG = "b12921"
SLOTS = 3
CONTEXT = 7680
REPEATS = 3
CASES = (
    ("baseline", 100, 128, 1),
    ("long_input", 2048, 128, 1),
    ("long_output", 100, 512, 1),
    ("parallel_2", 100, 128, 2),
    ("parallel_3", 100, 128, 3),
)
PROMPT_TEXT = (
    "A weather station records temperature, wind and rainfall every morning. "
    "Its observers check the instruments and note unusual conditions in a logbook. "
    "Several decades of measurements make it possible to compare seasons and "
    "estimate how the local climate has changed.\n"
)


def reduce_metric(values):
    ordered = sorted(values)
    position = 0.95 * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    p95 = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {"mean": mean(ordered), "median": median(ordered),
            "p50": median(ordered), "p95": p95}


def request_json(port, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        method = "POST" if body is not None else "GET"
        payload = json.dumps(body) if body is not None else None
        conn.request(method, path, payload, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            data = response.read()
            if response.status != 200:
                raise RuntimeError(f"{path}: HTTP {response.status}: {data[:600]!r}")
            return json.loads(data)
    finally:
        conn.close()


def complete(port, tokens, n_predict, slot, use_cache, barrier):
    payload = json.dumps({
        "prompt": tokens, "n_predict": n_predict, "stream": True,
        "temperature": 0, "ignore_eos": True, "seed": 42,
        "cache_prompt": use_cache, "id_slot": slot, "return_tokens": True,
    })
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    first = None
    final = None
    try:
        barrier.wait(timeout=10)
        start = perf_counter()
        conn.request("POST", "/completion", payload, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"/completion: HTTP {response.status}: {response.read()[:600]!r}")
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                stamp = perf_counter()
                event = json.loads(line[6:])
                if first is None and (event.get("tokens") or event.get("content")):
                    first = stamp
                if event.get("stop"):
                    final, end = event, stamp
                    break
    finally:
        conn.close()
    if final is None or first is None:
        raise RuntimeError("Completion stream ended without a token or final timing")
    timings = final["timings"]
    generated = timings["predicted_n"]
    if generated != n_predict or final.get("truncated") or final["id_slot"] != slot:
        raise RuntimeError(f"Unexpected completion length, context shift or slot: {final}")
    evaluated = timings["prompt_n"]
    if not use_cache and evaluated != len(tokens):
        raise RuntimeError(f"Cold request evaluated {evaluated} of {len(tokens)} tokens")
    tpot_ms = 1000 * (end - first) / (generated - 1)
    return start, first, end, {
        "slot": slot, "prompt_tokens": len(tokens), "output_tokens": generated,
        "prompt_tokens_evaluated": evaluated,
        "prompt_tokens_reused": len(tokens) - evaluated,
        "server_prefill_ms": timings["prompt_ms"],
        "server_decode_tps": timings["predicted_per_second"],
        "ttft_ms": 1000 * (first - start),
        "tpot_ms": tpot_ms,
        "latency_ms": 1000 * (end - start),
        "output_tps": 1000 / tpot_ms,
    }


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


@contextmanager
def rss_samples(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    # PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    samples, errors, stop = [], [], Event()

    def sample():
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        while True:
            if not query(handle, ctypes.byref(counters), counters.cb):
                errors.append(ctypes.WinError(ctypes.get_last_error()))
                return
            samples.append(counters.WorkingSetSize / 1024**2)
            if stop.wait(0.02):
                return

    worker = Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield samples
        if errors:
            raise errors[0]
    finally:
        stop.set()
        worker.join()
        kernel.CloseHandle(handle)


def measure_wave(port, pid, kv, case, tokens, n_predict, parallel, repeat, use_cache=False):
    barrier = Barrier(parallel)
    with ThreadPoolExecutor(max_workers=parallel) as pool, rss_samples(pid) as samples:
        jobs = [pool.submit(complete, port, tokens, n_predict, slot, use_cache, barrier)
                for slot in range(parallel)]
        results = [job.result() for job in jobs]
    starts, firsts, ends, metrics = zip(*results)
    wave_start = min(starts)
    wave_s = max(ends) - wave_start
    overlap_ms = 1000 * (min(ends) - max(firsts))
    if parallel > 1 and overlap_ms <= 0:
        raise RuntimeError(f"{case} wave {repeat}: decode windows did not overlap")
    key = {"kv": kv, "case": case, "parallel": parallel, "repeat": repeat}
    requests = [key | row | {
        "request_start_ms_in_wave": 1000 * (start - wave_start),
        "first_token_ms_in_wave": 1000 * (first - wave_start),
        "request_end_ms_in_wave": 1000 * (end - wave_start),
    } for row, start, first, end in zip(metrics, starts, firsts, ends)]
    wave = key | {
        "wave_latency_ms": 1000 * wave_s,
        "aggregate_tps": sum(row["output_tokens"] for row in metrics) / wave_s,
        "overlap_ms": overlap_ms, "rss_peak_mib": max(samples),
        "rss_samples": len(samples),
    }
    return requests, wave


def local_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def start_server(server, args, port, log_path):
    with log_path.open("wb") as log:
        process = subprocess.Popen([str(server), *args], stdout=log, stderr=subprocess.STDOUT,
                                   cwd=log_path.parent,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = perf_counter() + 60
            while process.poll() is None and perf_counter() < deadline:
                try:
                    if request_json(port, "/health").get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    sleep(0.15)
            else:
                raise RuntimeError(f"llama-server did not become ready; see {log_path}")
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def erase(port, slot):
    request_json(port, f"/slots/{slot}?action=erase", {})


def run_series(server, model, kv, threads, out):
    port = local_port()
    args = [
        "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "0", "-np", str(SLOTS), "-c", str(CONTEXT),
        "-t", str(threads), "-tb", str(threads), "-b", "512", "-ub", "512",
        "-fa", "on", "-ctk", kv, "-ctv", kv, "-cram", "0",
        "--no-kv-unified", "--no-context-shift", "--cont-batching", "--slots",
        "--slot-save-path", ".", "--no-cache-idle-slots", "--warmup", "--perf", "-lv", "4",
    ]
    requests, waves = [], []
    log_path = out / f"server-{kv}.log"
    with start_server(server, args, port, log_path) as process:
        tokens = request_json(port, "/tokenize", {
            "content": PROMPT_TEXT * 75, "add_special": True,
        })["tokens"]
        if len(tokens) < 2048:
            raise RuntimeError("Fixed text is too short for the desired prompt")
        # Exercise the HTTP generation path before starting the measurements.
        n_warmup = 32
        complete(port, tokens[:100], n_warmup, 0, False, Barrier(1))
        for case, n_input, n_output, parallel in (*CASES, ("prompt_cache", 2048, 128, 1)):
            use_cache = case == "prompt_cache"
            for repeat in range(1, REPEATS + 1):
                if not use_cache or repeat == 1:
                    for slot in range(parallel):
                        erase(port, slot)
                rows, wave = measure_wave(
                    port, process.pid, kv, case, tokens[:n_input], n_output, parallel, repeat,
                    use_cache=use_cache,
                )
                requests.extend(rows)
                waves.append(wave)
                reused = [row["prompt_tokens_reused"] for row in rows]
                print(f"{kv:4s} {case:12s} {repeat}/{REPEATS}: "
                      f"{wave['wave_latency_ms']:.0f} ms, "
                      f"{wave['aggregate_tps']:.1f} tok/s, reused={reused}", flush=True)

    cache_counts = [row["prompt_tokens_reused"] for row in requests
                    if row["case"] == "prompt_cache"]
    if cache_counts[0] != 0 or min(cache_counts[1:]) < 2000:
        raise RuntimeError(f"Unexpected cold/warm cache behavior: {cache_counts}")
    log = log_path.read_text(encoding="utf-8", errors="replace")
    matches = [
        re.search(r"^.*(?:Flash Attention was .*enabled|flash_attn\s*=\s*enabled).*$",
                  log, re.M | re.I),
        re.search(r"^.*CPU.*KV buffer size.*$", log, re.M),
        re.search(rf"^.*K \({kv}\).*V \({kv}\).*$", log, re.M),
    ]
    if not all(matches):
        raise RuntimeError(f"Could not verify Flash Attention and CPU {kv} KV in {log_path}")
    config = {"kv": kv, "server_arguments": [Path(arg).name if arg == str(model) else arg
                                             for arg in args],
              "engine_log_evidence": [match.group().strip() for match in matches]}
    return requests, waves, config, tokens[:2048]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
                         for row in rows)


def summarize(requests, waves):
    rows = []
    for kv in ("f16", "q8_0"):
        for case, n_input, n_output, parallel in CASES:
            group = [r for r in requests if r["kv"] == kv and r["case"] == case]
            batches = [w for w in waves if w["kv"] == kv and w["case"] == case]
            if len(group) != parallel * REPEATS or len(batches) != REPEATS:
                raise RuntimeError(f"Incomplete group: {kv}/{case}")
            row = {
                "model": MODEL_NAME, "weights": WEIGHT_QUANT, "engine": ENGINE_TAG,
                "kv": kv, "case": case, "prompt_tokens": n_input, "output_tokens": n_output,
                "parallel": parallel, "waves": len(batches), "requests": len(group),
            }
            for key, data in [
                *((metric, group) for metric in ("ttft_ms", "tpot_ms", "latency_ms", "output_tps")),
                *((metric, batches) for metric in ("aggregate_tps", "rss_peak_mib")),
            ]:
                stats = reduce_metric([entry[key] for entry in data])
                fields = ("mean", "median", "p50", "p95") if key in (
                    "ttft_ms", "latency_ms"
                ) else ("mean", "median")
                row.update({f"{key}_{field}": stats[field] for field in fields})
            rows.append(row)
    return rows


def hardware():
    command = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
        "$cpu=Get-CimInstance Win32_Processor | Select-Object -First 1; "
        "$os=Get-CimInstance Win32_OperatingSystem; "
        "@{cpu=$cpu.Name.Trim(); physical_cores=$cpu.NumberOfCores; "
        "logical_cores=$cpu.NumberOfLogicalProcessors; "
        "ram_gib=[math]::Round($os.TotalVisibleMemorySize / 1MB, 2); "
        "os=$os.Caption; windows_build=$os.BuildNumber} | ConvertTo-Json -Compress"
    )
    info = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command", command], encoding="utf-8",
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return json.loads(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", default=Path("results"), type=Path)
    parser.add_argument("--threads", default=8, type=int)
    args = parser.parse_args()
    if os.name != "nt" or args.threads < 1:
        parser.error("Use Windows and a positive thread count")
    server, model = args.server.resolve(), args.model.resolve()
    out = args.output.resolve()
    with model.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    if sha256 != MODEL_SHA256:
        parser.error(f"Model hash does not match the pinned GGUF: {sha256}")
    version = subprocess.run([str(server), "--version"], capture_output=True, check=True,
                             text=True, encoding="utf-8", errors="replace")
    version_text = (version.stdout + version.stderr).strip()
    if "12921" not in version_text:
        parser.error(f"Expected llama.cpp {ENGINE_TAG}, found {version_text}")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "started_at": datetime.now().astimezone().isoformat(),
        "engine_version": version_text, "engine_tag": ENGINE_TAG,
        "model": MODEL_NAME, "gguf_file": model.name, "gguf_bytes": model.stat().st_size,
        "gguf_sha256": sha256, "gguf_revision": MODEL_REVISION, "weight_quant": WEIGHT_QUANT,
        "hardware": hardware(), "python": platform.python_version(),
        "repeats_per_point": REPEATS, "temperature": 0, "seed": 42,
        "ignore_eos": True, "rss_sampling_interval_ms": 20, "configurations": [],
    }
    requests, waves = [], []
    first_tokens = None
    for kv in ("f16", "q8_0"):
        series, batches, config, tokens = run_series(server, model, kv, args.threads, out)
        if first_tokens is not None and tokens != first_tokens:
            raise RuntimeError("Prompt token IDs differed between configurations")
        first_tokens = tokens
        requests.extend(series)
        waves.extend(batches)
        manifest["configurations"].append(config)
    manifest["finished_at"] = datetime.now().astimezone().isoformat()
    manifest["prompt_ids_sha256"] = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    (out / "conditions.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    write_csv(out / "requests.csv", requests)
    write_csv(out / "waves.csv", waves)
    write_csv(out / "summary.csv", summarize(requests, waves))
    write_csv(out / "prompt_cache.csv", [
        row | {"cache_state": "cold" if row["repeat"] == 1 else "warm"}
        for row in requests if row["case"] == "prompt_cache"
    ])
    print(f"Wrote {len(requests)} requests, {len(waves)} waves, and 10 summary rows to {out}")


if __name__ == "__main__":
    main()
