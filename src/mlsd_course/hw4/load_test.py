"""Нагрузочное тестирование сервиса LLM-судьи.

Сценарий A — пропускная способность самого сервиса: ответы судьи из кэша, без LLM.
Сценарий B — сквозной прогон с LLM: вызов модели имитируется задержкой из реальных замеров
Groq (бэкенд sim), без обращения к API; B2 — то же с лимитом бесплатного тарифа Groq
(10 запросов в минуту);
B3 — расчёт времени прогона релиза при разных лимитах провайдера;
B4 — пропускная способность POST /batch (имитация LLM): последовательно и параллельно.

Запуск: uv run python -m mlsd_course.hw4.load_test
Результаты (только агрегаты): reports/hw4/load_test.json и графики reports/hw4/*.png.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from mlsd_course.hw4.pipeline import DEFAULT_CACHE, cached_latencies

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports" / "hw4"
CLK = os.sysconf("SC_CLK_TCK")
CONCURRENCY = [1, 2, 4, 8, 16, 32]


def cached_payloads(cache_dir: Path = DEFAULT_CACHE) -> list[dict]:
    """Запросы, ответы на которые есть в кэше (repeat 0). В отчёт не попадают."""
    out = []
    for path in sorted(Path(cache_dir).glob("groq_*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("repeat") == 0:
            out.append({"query": rec["query"], "intent": rec["intent"], "top3": rec["top3"]})
    return out


def _pids(port: int) -> list[int]:
    """Процесс uvicorn и все его дочерние процессы (воркеры)."""
    res = subprocess.run(["pgrep", "-f", "--", f"--port {port}"], capture_output=True, text=True)
    pids = [int(p) for p in res.stdout.split()]
    queue = list(pids)
    while queue:
        kids = subprocess.run(["pgrep", "-P", str(queue.pop())], capture_output=True, text=True)
        for k in map(int, kids.stdout.split()):
            pids.append(k)
            queue.append(k)
    return pids


def _proc_usage(pids: list[int]) -> tuple[float, float]:
    """Суммарное процессорное время (с) и RSS (МБ) процессов сервиса."""
    cpu, rss = 0.0, 0.0
    for pid in pids:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            cpu += (int(stat[11]) + int(stat[12])) / CLK
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS"):
                    rss += int(line.split()[1]) / 1024
        except (FileNotFoundError, ProcessLookupError):
            continue
    return cpu, rss


class Server:
    """Сервис в отдельном процессе uvicorn с заданными переменными окружения."""

    def __init__(self, port: int, env: dict[str, str], workers: int = 1) -> None:
        self.port, self.env, self.workers = port, env, workers

    def __enter__(self) -> Server:
        cmd = [
            sys.executable, "-m", "uvicorn", "mlsd_course.hw4.service:app",
            "--port", str(self.port), "--workers", str(self.workers), "--log-level", "warning",
        ]  # fmt: skip
        self.proc = subprocess.Popen(cmd, env={**os.environ, **self.env}, cwd=ROOT)
        for _ in range(100):
            try:
                if httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        time.sleep(1.0 if self.workers > 1 else 0.2)
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=20)


async def _load(url: str, payloads: list[dict], n: int, conc: int, offset: int = 0) -> tuple:
    """Один процесс генератора: n запросов при conc одновременных; задержки и число ошибок."""
    lat, errors, sem = [], 0, asyncio.Semaphore(conc)
    limits = httpx.Limits(max_connections=conc, max_keepalive_connections=conc)
    async with httpx.AsyncClient(base_url=url, timeout=300, limits=limits) as client:

        async def one(i: int) -> None:
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post("/judge", json=payloads[(offset + i) % len(payloads)])
                    ok = r.status_code == 200
                except httpx.HTTPError:
                    ok = False
                lat.append(time.perf_counter() - t0)
                errors += int(not ok)

        await asyncio.gather(*(one(i) for i in range(n)))
    return lat, errors


def _load_proc(args: tuple) -> tuple:
    return asyncio.run(_load(*args))


GEN_PROCS = 4  # процессов генератора нагрузки: один процесс Python упирается в ~1000 RPS


def _run(url: str, payloads: list[dict], n: int, conc: int) -> dict:
    """Нагрузка с conc одновременными клиентами, разнесёнными по процессам генератора."""
    procs = min(conc, GEN_PROCS)
    jobs = [
        (url, payloads, n // procs + (i < n % procs), conc // procs + (i < conc % procs), i * 7)
        for i in range(procs)
    ]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(procs) as ex:
        parts = list(ex.map(_load_proc, jobs))
    wall = time.perf_counter() - t0
    lat = [x for p in parts for x in p[0]]
    errors = sum(p[1] for p in parts)
    a = np.array(lat) * 1000
    return {
        "concurrency": conc,
        "requests": n,
        "errors": errors,
        "wall_s": round(wall, 2),
        "rps": round(n / wall, 2),
        "p50_ms": round(float(np.percentile(a, 50)), 1),
        "p95_ms": round(float(np.percentile(a, 95)), 1),
        "p99_ms": round(float(np.percentile(a, 99)), 1),
    }


def sweep(
    port: int, payloads: list[dict], n_of, levels: list[int], label: str, repeats: int = 1
) -> list[dict]:
    """Серия уровней параллельности; при repeats > 1 — медиана и разброс rps по повторам."""
    url = f"http://127.0.0.1:{port}"
    rows = []
    _run(url, payloads, 20, 4)  # прогрев
    for conc in levels:
        pids = _pids(port)
        runs = []
        for _ in range(repeats):
            cpu0, _ = _proc_usage(pids)
            row = _run(url, payloads, n_of(conc), conc)
            cpu1, rss = _proc_usage(pids)
            row["cpu_pct"] = round(100 * (cpu1 - cpu0) / row["wall_s"], 1)
            row["rss_mb"] = round(rss, 1)
            runs.append(row)
        row = dict(sorted(runs, key=lambda r: r["rps"])[len(runs) // 2])  # медианный по rps
        row["repeats"] = repeats
        row["rps_min"] = min(r["rps"] for r in runs)
        row["rps_max"] = max(r["rps"] for r in runs)
        print(label, row, flush=True)
        rows.append(row)
    return rows


def _post_batch(url: str, items: list[dict]) -> dict:
    r = httpx.post(f"{url}/batch", json={"items": items}, timeout=600)
    r.raise_for_status()
    return r.json()["summary"]


def batch_run(port: int, payloads: list[dict], n_items: int, n_batches: int) -> dict:
    """n_batches одновременных POST /batch по n_items элементов; имитация LLM, без лимита."""
    url = f"http://127.0.0.1:{port}"
    items = [{**payloads[i % len(payloads)], "baseline_position": 1} for i in range(n_items)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(n_batches) as ex:
        sums = list(ex.map(lambda _: _post_batch(url, items), range(n_batches)))
    wall = time.perf_counter() - t0
    total = n_items * n_batches
    return {
        "batches": n_batches,
        "items_per_batch": n_items,
        "wall_s": round(wall, 2),
        "items_per_s": round(total / wall, 2),
        "batch_latency_s": round(max(x["latency_s"] for x in sums), 2),
        "errors": 0,
    }


# Лимиты провайдеров для расчёта B3: запросов в минуту, токенов в минуту, запросов в сутки.
PROVIDERS = {
    "Groq, бесплатный тариф": (10, 8_000, 100),
    "Groq, платный тариф (допущение)": (1_000, 300_000, None),
    "AlfaGen, 1 инстанс (допущение)": (600, 1_000_000, None),
}


def release_time_s(calls: int, rpm: int, tpm: int, rpd: int | None, tokens: float,
                   workers: int, latency: float) -> float:  # fmt: skip
    """Время прогона: ограничение — минимум из rpm, tpm/токены и параллельности.

    При суточном лимите rpd порции по rpd вызовов разнесены на сутки: между порциями ждём
    86 400 с, последняя порция идёт без ожидания после себя.
    """
    per_min = min(rpm, tpm / tokens, workers * 60 / latency)
    if rpd is None or calls <= rpd:
        return calls / per_min * 60
    full_days = -(-calls // rpd) - 1  # число ожиданий между порциями
    last = calls - full_days * rpd
    return full_days * 86_400 + last / per_min * 60


def scenario_b3(latency: float, tokens: float = 510, workers: int = 16) -> list[dict]:
    rows = []
    for name, (rpm, tpm, rpd) in PROVIDERS.items():
        for n_queries, repeats in [(400, 1), (400, 3), (6179, 1), (6179, 3)]:
            calls = n_queries * repeats
            t = release_time_s(calls, rpm, tpm, rpd, tokens, workers, latency)
            rows.append(
                {"provider": name, "queries": n_queries, "repeats": repeats, "calls": calls,
                 "hours": round(t / 3600, 2)}
            )  # fmt: skip
    return rows


def plot(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, label in [("a_1worker", "1 воркер"), ("a_4workers", "4 воркера")]:
        rows = res[key]
        c = [r["concurrency"] for r in rows]
        lo = [r["rps"] - r["rps_min"] for r in rows]
        hi = [r["rps_max"] - r["rps"] for r in rows]
        ax[0].errorbar(
            c, [r["rps"] for r in rows], yerr=[lo, hi], marker="o", capsize=3, label=label
        )
        ax[1].plot(c, [r["p50_ms"] for r in rows], marker="o", label=f"p50, {label}")
        ax[1].plot(c, [r["p95_ms"] for r in rows], marker="o", ls="--", label=f"p95, {label}")
    ax[0].set(xscale="log", xlabel="Параллельных клиентов", ylabel="Запросов в секунду",
              title="A: пропускная способность (кэш), медиана и разброс")  # fmt: skip
    ax[1].set(xscale="log", yscale="log", xlabel="Параллельных клиентов", ylabel="мс",
              title="A: задержка ответа (кэш)")  # fmt: skip
    for a in ax:
        a.set_xticks(CONCURRENCY, [str(x) for x in CONCURRENCY])
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "load_a_service.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rows = res["b1_llm_no_limit"]
    c = [r["concurrency"] for r in rows]
    ax[0].plot(c, [r["rps"] for r in rows], marker="o", label="без лимита провайдера")
    ax[0].plot(c, [x / res["llm_latency_mean_s"] for x in c], ls=":", label="идеал: N / задержка")
    b2 = res["b2_llm_limit_10rpm"]
    ax[0].axhline(10 / 60, color="red", ls="--", label="лимит 10 запросов/мин")
    ax[0].scatter(
        [b2["concurrency"]], [b2["rps"]], color="red", zorder=5, label="B2: замер с лимитом"
    )
    ax[0].set(xscale="log", yscale="log", xlabel="Параллельных вызовов LLM",
              ylabel="Запросов в секунду", title="B: сквозной прогон с LLM")  # fmt: skip
    ax[0].set_xticks(CONCURRENCY, [str(x) for x in CONCURRENCY])
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    b3 = [r for r in res["b3_release_time"] if r["queries"] == 6179]
    labels = [f"{r['provider'].split(' (')[0]}\n{r['repeats']} повт." for r in b3]
    ax[1].barh(labels, [r["hours"] for r in b3], color="tab:orange")
    ax[1].set(xscale="log", xlabel="Часов на прогон 6 179 запросов",
              title="B3: время прогона релиза")  # fmt: skip
    for i, r in enumerate(b3):
        label = f"{r['hours']:.0f}" if r["hours"] >= 100 else f"{r['hours']:g}"
        ax[1].text(r["hours"], i, f" {label} ч", va="center", fontsize=8)
    ax[1].tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(REPORTS / "load_b_llm.png", dpi=120)
    plt.close(fig)


def main() -> None:
    payloads = cached_payloads()
    lat = cached_latencies(DEFAULT_CACHE)
    res: dict = {
        "n_payloads": len(payloads),
        "llm_latency_mean_s": round(float(np.mean(lat)), 3),
        "llm_latency_p50_s": round(float(np.median(lat)), 3),
        "llm_latency_p95_s": round(float(np.percentile(lat, 95)), 3),
        "cpu_count": os.cpu_count(),
    }
    cache_env = {"JUDGE_BACKEND": "groq", "JUDGE_OFFLINE": "1"}
    with Server(8811, cache_env):
        res["a_1worker"] = sweep(8811, payloads, lambda c: 2000, CONCURRENCY, "A1", 3)
    with Server(8812, cache_env, workers=4):
        res["a_4workers"] = sweep(8812, payloads, lambda c: 2000, CONCURRENCY, "A4", 3)
    with Server(8813, {"JUDGE_BACKEND": "sim", "JUDGE_RPM": "0"}):
        # 50 запросов на клиента: короткие прогоны занижают rps из-за последних медленных ответов
        res["b1_llm_no_limit"] = sweep(8813, payloads, lambda c: 50 * c, CONCURRENCY, "B1")
    sim_limit = {"JUDGE_BACKEND": "sim", "JUDGE_RPM": "10", "JUDGE_TPM": "1000000"}
    with Server(8814, sim_limit):
        res["b2_llm_limit_10rpm"] = _run("http://127.0.0.1:8814", payloads, 25, 8)
        print("B2", res["b2_llm_limit_10rpm"], flush=True)
    b4 = {}
    for name, workers in [("sequential", 1), ("parallel_8", 8)]:
        env = {"JUDGE_BACKEND": "sim", "JUDGE_RPM": "0", "JUDGE_BATCH_WORKERS": str(workers)}
        with Server(8815, env):
            b4[name] = batch_run(8815, payloads, 80, 1)
            print("B4", name, b4[name], flush=True)
            if workers == 8:
                b4["parallel_8x2"] = batch_run(8815, payloads, 80, 2)
                print("B4 parallel_8x2", b4["parallel_8x2"], flush=True)
    res["b4_batch"] = b4
    res["b3_release_time"] = scenario_b3(res["llm_latency_mean_s"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "load_test.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot(res)


if __name__ == "__main__":
    main()
