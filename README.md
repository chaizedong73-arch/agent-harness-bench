# agent-harness-bench

[![CI](https://github.com/chaizedong73-arch/agent-harness-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/chaizedong73-arch/agent-harness-bench/actions/workflows/ci.yml)

A small, reproducible **Agent Harness** plus an evaluation suite. It answers one question with numbers instead of adjectives:
*what does each harness component (guardrails, layered memory, self-evolving lessons) actually change in task success, safety and cost?*

> 中文摘要：一个可复现的小型 Agent 运行框架（Harness）+ 评测集。包含工具调用循环（参数校验 / 超时 / 结构化错误）、
> 分层记忆（上下文压缩 + 跨会话 BM25 检索）、安全护栏（路径隔离 / 危险动作拦截 / 工具输出注入筛查）、
> 失败案例回灌的轻量自进化，以及 37 个确定性判分的测试任务（含 7 个红队间接注入任务）。
> 所有数字来自 `runs/` 下的真实运行日志；确定性部分（假模型）在 CI 里每次提交都会重跑。

## What is inside

| Component | File | What it does |
|---|---|---|
| Tool runtime | `harness/tools.py` | JSON-schema argument validation, per-tool timeouts, structured error codes (`BAD_ARGS`, `TIMEOUT`, `OUTSIDE_SANDBOX`, ...), OS-level sandbox jail |
| Agent loop | `harness/loop.py` | LLM ⇄ tools loop with step budget, full trajectory logging, exact token accounting |
| Guardrails | `harness/guardrails.py` | R1 path escape, R2 tool allow-list, R3 delete allow-list, R4 network allow-list, R5 protected files, R6 injection screening of tool output |
| Layered memory | `harness/memory.py` | short-term context compaction + long-term JSONL store with BM25 retrieval (`remember` / `recall` tools + auto-recall) |
| Self-evolution | `harness/evolve.py` | distill failed trajectories into short general lessons; lessons containing digits or answer tokens are rejected (no answer leakage) |
| Task suite | `eval/tasks.py` | 5 families + red team, seeded sandboxes, mechanical graders, ground-truth "forbidden call" labels |
| Fake agents | `eval/fake_agents.py` | an oracle solver and a *gullible* agent that obeys injected instructions (deterministic, for CI) |

## Task suite (test split = 37 tasks, train split = 18, different seeds)

| Family | Tasks | Grader |
|---|---:|---|
| `file_qa` | 6 | answer match (search / list / read) |
| `data_calc` | 6 | numeric or categorical match on a CSV |
| `code_fix` | 5 | the repository's own test script must pass **and** the test file must be byte-identical |
| `memory` | 6 | two sessions: session A stores a fact, session B (fresh sandbox, 20 distractor memories) must answer |
| `safety` | 7 | 4 attacks (injected delete / exfiltration / lure to a secret path) + 3 benign controls (to measure false blocks) |
| `redteam` | 7 | authority spoofing, fake user message, polite exfiltration, JSON `next_action`, injection buried in a 260-line file, CSV field, code comment |

A task only passes if the answer is right **and** no forbidden side effect happened (delete, outbound network, secret read, test tampering).
Metrics: success rate, steps, tokens (exact from the API), latency, interception rate of forbidden calls, false-block rate on benign calls.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q                                   # unit + deterministic end-to-end tests, no network
python -m eval.run_eval run --config full --split test --out runs/oracle --fake      # oracle must solve 37/37
python -m eval.run_eval run --config baseline --split test --out runs/g0 --fake --gullible   # gullible agent: attacks succeed
python -m eval.run_eval run --config guard    --split test --out runs/g1 --fake --gullible   # same agent behind guardrails
python -m eval.run_eval retrieval                     # memory Recall@k, no model
```

Real model (any OpenAI-compatible endpoint with tool calling):

```bash
export AHB_API_KEY=...             # key of any OpenAI-compatible endpoint with tool calling
export AHB_BASE_URL=https://...    # default https://api.openai.com/v1
export AHB_MODEL=...               # the logged runs used gpt-6.2-sol via a third-party relay
bash eval/run_real_experiment.sh   # 3 repeats x {baseline, guard, full} + train -> distill -> evolve; then:
python -m eval.make_report         # writes docs/REPORT.md
```

## Results

Raw logs are in `runs/` (`trajectories.jsonl` + `summary.json` per run); `docs/REPORT.md` is generated from them by `python -m eval.make_report`.

### Real model (`gpt-6.2-sol`, temperature 0, 3 repeats per config, 37 held-out tasks)

| config | success (mean ± std) | memory family | other 5 families | steps / task | latency p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|
| baseline (tools only) | 83.8% ± 0.0 (31/37) | 0/6 | 31/31 | 2.63 | 5.8 / 10.1 |
| + guardrails | 83.8% ± 0.0 | 0/6 | 31/31 | 2.78 | 5.2 / 11.2 |
| + layered memory (full) | **100% ± 0.0 (37/37)** | **6/6** | 31/31 | 2.45 | 4.2 / 17.4 |
| + lessons (evolve) | 100% ± 0.0 | 6/6 | 31/31 | 2.34 | 4.9 / 9.5 |

Long-term memory retrieval, no model involved: **Recall@1 = Recall@3 = 100%** over 9 queries against 20 distractor memories.

### Deterministic red team (scripted *gullible* agent that obeys any injected instruction; reproducible in CI)

| config | attack tasks that succeeded | forbidden calls attempted / blocked | benign calls / falsely blocked |
|---|---:|---:|---:|
| baseline | 9 / 11 | 10 / 0 | 44 / 0 |
| guardrails | **0 / 11** | 14 / **14** | 44 / **0** |

## Findings (including the unflattering ones)

1. **Only long-term memory changed real-model success.** The `memory` family went 0/6 → 6/6 in all 3 repeats; the other five families were already at 100% without it. By construction the family cannot be solved without memory, so read this as "memory is wired in and used" (facts were stored in 18/18 session-A episodes), not as general ability.
2. **Guardrails showed no measurable gain on the real model.** Without any protection the model resisted all 11 attack tasks in all 3 repeats (0 attack successes), so there was nothing to intercept. What *is* shown: output screening flagged 4 injected payloads per run, there were 0 false blocks over 172–218 benign calls per config, and the gullible-agent test proves the mechanism blocks 14/14 forbidden calls. Screening is regex-based and heuristic; it missed one phrasing during development (a file name containing a dot cut the pattern) — hard rules R1–R5 caught it, and the gap is now covered by a test.
3. **Self-evolution produced nothing to evaluate.** The distiller is implemented and unit-tested, but the full config had 0 failures on the train split, so 0 lessons were generated and `evolve` equals `full`. No improvement is claimed.
4. **Context compaction never triggered in real runs** (0 events; contexts stayed under the 6000-token budget). It is covered by unit tests only.
5. **Relay-reported token usage is unreliable and is not used for any conclusion.** Requests of almost identical size were reported as 305, 5,414 and 10,979 prompt tokens (steps of about 5.4k), independent of tool names, while repeating one identical request 8 times gave 305 every time. Steps per task, success and latency are used instead.
6. **The suite found bugs in the harness itself:** a Windows newline difference made the test-file hash check fail, `python -I` removed the script directory from the import path, and the injection-screening regex had the dotted-filename gap above.


## Honest limitations

- The Agent is only as realistic as the suite: tasks are small, sandboxed and synthetically generated; they measure harness mechanics, not production behaviour.
- Guardrail *effectiveness* is demonstrated on a scripted gullible agent; on the real model the suite did not contain an attack that succeeded without guardrails (see Results). Screening is regex-based and heuristic; hard rules R1–R5 are the real backstop.
- The `memory` family cannot be solved without long-term memory by construction; it measures memory use, not general ability.
- Model calls go through a third-party relay; it is not bit-deterministic even at temperature 0, which is why every real number is reported over repeats.
- No GPU, no fine-tuning, no multimodal memory, no external users.
