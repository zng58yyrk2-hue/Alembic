# Alembic

**A local AI agent workbench for a MacBook Air.**

Alembic is an agent harness around the open model **Qwen4-35B-A3B**, running fully on a 32 GB MacBook Air with
llama.cpp. It plans the work, writes the files, runs the tests in a sandbox, looks at what it built and checks
the result before it answers. Files, tests and previews stay on the laptop; web search is optional.

You can read about the project on [devonarium.com/elsewhere](https://devonarium.com/elsewhere).

> **Status:** a personal research project, still in the workshop. It is tuned for one machine (Apple
> Silicon, 32 GB, macOS) and one model. Expect to adjust paths and settings for yours.

## What it does

- **Planner**: writes a checklist and works through it.
- **Sandbox**: every command the model runs is sealed off from the rest of the Mac by a deny-by-default
  macOS Seatbelt profile (no network, no home folder, writes only in a temporary folder).
- **Eyes**: opens the web pages it builds in an offline headless browser and looks at screenshots.
- **Ledger**: the final report lists what the tools really did, written by the host, not by the model.
- **Team (Ultra)**: splits a big job between up to four helpers, each with its own files.
- **Judge (Max)**: compares independent attempts before answering.
- **Memory guard**: stops before the Mac runs short of memory.
- **Recall**: keeps the model's cache warm, so long conversations are not re-read from the start.

## Modes

The workbench has three modes and a five-step thinking control.

| Mode | What it is for |
| --- | --- |
| **Chat** | Questions and conversation. Can read pasted images and, if you allow it, search the web. |
| **Work** | One agent with tools: writes files, runs code and tests, checks pages it builds. |
| **Ultra** | A lead agent writes one plan, gives up to four helpers their own files, re-checks every part and assembles the result. Best for large projects with separate pages, files or modules. |

| Thinking | Meaning |
| --- | --- |
| **Off** | No thinking step; answers straight away. |
| **Low** | A quick think. Good for small edits. |
| **High** | The everyday default. |
| **Extra High** | Slower and more careful on every step. |
| **Max** | Up to three independent attempts, each in its own sandbox; a judge checks each one against the problem and only an answer that holds up is returned. |

Ultra and Max can be switched on together. The engine also switches between three memory profiles on its own:
**Balanced** (5 slots, long context, for Ultra, Max and long chats), **Turbo** (2 slots, a small draft model
guessing ahead, fastest for solo code and maths) and **Vision** (reads pasted images).

## Requirements

- macOS on Apple Silicon, 32 GB of memory recommended (the model alone takes about 20 GB).
- [LM Studio](https://lmstudio.ai) with its llama.cpp (Metal) backend and the `lms` command-line tool.
  Alembic borrows LM Studio's `llama-server`: it unloads LM Studio's copy of the model while it runs and
  puts it back when it stops.
- The model **Qwen4-35B-A3B** as GGUF (the benchmarks used unsloth's `UD-IQ4_XS` quant), downloaded in LM Studio.
- Python 3.9 or newer for the host (standard library only; the macOS system Python works), plus Google Chrome for the page checks.
- Optional: the 229 MB draft model `dflash2-Qwen4-35B-A3B-Q4_K_M.gguf` in `models/` for Turbo's speculative decoding.

## Install

```bash
git clone https://github.com/zng58yyrk2-hue/Alembic.git
cd Alembic
python3 -I scripts/setup_runtime.py
```

`setup_runtime.py` downloads (once, about 150 MB) a standalone Python 3.12 and the libraries the sandbox offers
to the model: numpy, scipy, sympy, networkx, z3, pandas, pillow and matplotlib. Everything goes into
`runtime/` and `sandbox_libs/`, which are git-ignored.

If your LM Studio backend or model file is in a different place, copy the example config and change only the
keys that differ:

```bash
cp configs/runtime.example.json configs/runtime.local.json
```

## Use

Try the page first with a scripted stand-in model (no model download needed):

```bash
python3 -I scripts/workbench.py --demo --open
```

Run it with the real model. The model loads when you send the first message and is released after 15 idle
minutes:

```bash
python3 -I scripts/workbench.py --open
```

The workbench serves on `127.0.0.1` only, and the address it prints carries a one-time token. Stop it with
Ctrl-C: running sessions are stopped and the model is given back to LM Studio. After a crash,
`python3 -I scripts/recover_runtime.py` cleans up without starting a model.

There is also a command-line client: `python3 -I scripts/harness_cli.py --help`.

## Tests

```bash
python3 -I scripts/run_all_tests.py
```

The suite (about 570 tests, a few minutes) uses a fake model server and needs no model. A few tests use Google
Chrome for real screenshots and are skipped when it is missing. Run `setup_runtime.py` first: without the
sandbox runtime, the tool and team tests fail. Two tests that run code with the system `/usr/bin/python3`
inside the sandbox fail on Macs where that file is only Xcode's launcher stub; the workbench itself uses the
downloaded Python 3.12 and is not affected.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/backend/` | Starting and watching `llama-server`, memory watchdog, chat template. |
| `src/harness/` | The agent loop, tools, sessions, scheduler, Ultra team, Max mode, web search, visual checks. |
| `src/server/` | The workbench's local HTTP server and runtime profiles. |
| `src/verifiers/` | Seatbelt sandbox, headless-browser capture, pixel checks. |
| `src/core/` | Earlier Max engine experiments (parallel attempts with confidence scoring). |
| `web/` | The workbench page (plain HTML, CSS and JavaScript, offline fonts and art). |
| `vendor/web/` | Offline copies of three.js, d3, Chart.js and matter.js for pages the model builds. |
| `eval/` | Frozen task sets, graders and benchmark harnesses. |
| `scripts/` | Workbench, CLI, setup, benchmarks and probes. |
| `tests/` | Unit and integration tests. |

## Credits

Designed and directed by Devon Zou. The code was written with Claude Code, Codex and Antigravity, and each
change was reviewed by a different assistant from the one that wrote it.

Third-party files keep their own licences: EB Garamond (SIL Open Font License, `web/fonts/OFL.txt`) and the
libraries in `vendor/web/` (see `vendor/web/licenses/`). Qwen4-35B-A3B is not included; it is distributed by
its authors under their own licence.

## License

[MIT](LICENSE)
