# AREIS v5

Voice/text PC agent: a local model for simple tasks, a cloud brain for hard ones
(Phase 2), and a correction loop that makes it improve over time (Phase 3).

**Current state: Phase 3.** Local model + Gemini, a router between them, confidence gating, a chat window, and a correction loop that turns your fixes into skills. One tool (`play_youtube`).

## Layout

```
areis/
  app.py           desktop app window (python -m areis.app)
  ui/index.html    the app's interface (HTML/CSS/JS, loaded from disk, no web server)
  ui/mock.js       fake backend for previewing the UI in a browser (index.html?mock)
  ui/areis.ico     app icon (scripts/make_icon.py draws it)
  __main__.py      terminal mode (python -m areis)
  launch.py        terminal mode + automatic llama-server start/stop (AREIS.bat)
  agent.py         one turn: route -> brain -> gate -> tools -> reply
  router.py        local vs Gemini, with a plain-language reason
  gating.py        act, or state confidence and ask first
  memory.py        Phase 3: SQLite action_log / corrections / skills, matching, promotion
  config.py        loads config.toml over config.example.toml
  server.py        starts llama-server with the right flags
  doctor.py        checks each layer separately
  llm/base.py      shared ChatResult/ToolCall shapes for both brains
  llm/local.py     llama-server client (OpenAI-compatible HTTP)
  llm/gemini.py    Gemini REST client (same chat() shape)
  tools/__init__.py  tool registry; every call goes through Registry.dispatch()
  tools/youtube.py   play_youtube
  voice/stt.py     push-to-talk + faster-whisper (CPU)
  voice/tts.py     Windows text-to-speech
scripts/setup.ps1  venv + deps + config.toml + icon + AREIS.lnk
scripts/make-shortcut.ps1  (re)creates AREIS.lnk; -Desktop also puts one on your Desktop
tests/test_offline.py  router/gating/Gemini-format tests; no server, key or browser needed
tests/test_memory.py   Phase 3 correction/skill lifecycle with fake brains; no server or key needed
tests/scenarios.py     37 real conversations (77 steps) against the real models; writes data/scenario_report.md
```

## Setup (Windows)

### 1. llama.cpp

1. Open https://github.com/ggml-org/llama.cpp/releases and take the newest `bNNNNN` build.
   These are marked "pre-release"; the release marked "Latest" may have no binaries attached.
   (Tested with b13418.)
2. Download two zips: `llama-<build>-bin-win-cuda-12.4-x64.zip` and
   `cudart-llama-bin-win-cuda-12.4-x64.zip`. Pick the 12.4 build unless `nvidia-smi` shows a
   CUDA version at least as new as the 13.x build.
3. Unzip **both into the same folder**, e.g. `C:\llama.cpp\`. You should have `C:\llama.cpp\llama-server.exe`.

### 2. The model

Download a **single-file** Qwen2.5-7B **Instruct** Q4_K_M GGUF (~4.7 GB), e.g.
`Qwen2.5-7B-Instruct-Q4_K_M.gguf` from `bartowski/Qwen2.5-7B-Instruct-GGUF` on Hugging Face.
Put it at e.g. `C:\models\`. (Qwen's own repo splits Q4_K_M into two parts; if you use
that, point `model_path` at the `-00001-of-00002` file and keep both files together.)

### 3. Python environment

From the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Then edit `config.toml`: set `llama_server_path` and `model_path`.

### 4. Start llama-server (terminal 1, leave it running)

```powershell
.\.venv\Scripts\python.exe -m areis.server
```

It prints the exact command it runs. The important flags:

| Flag | Why |
|---|---|
| `--jinja` | Uses the GGUF's chat template so Qwen's tool calls come back as structured `tool_calls`. Without it, tool calling breaks. |
| `-ngl 20` | GPU layers. The model has 28; all 28 + cache need ~5.3 GB of VRAM. With desktop apps using ~2 GB, 20 is a safe start. |
| `-c 4096` | Context size. Small context = small KV cache = more room for layers. |

**Tuning `gpu_layers`:** wait for `server is listening`, then run `nvidia-smi`. If more
than ~600 MB is free, raise `gpu_layers` by 2–4 and restart; if it fails with out of
memory, lower it. Closing GPU-heavy apps (games, Discord, browsers) frees VRAM.
Watch the server's `eval time ... tokens per second` line: under ~5 tok/s usually means
Windows is spilling VRAM into system RAM, so lower `gpu_layers`.

### 5. Gemini key (optional but needed for Phase 2 routing)

Get a free key at https://aistudio.google.com/apikey and put it in `config.toml`:

```toml
[gemini]
api_key = "your-key"
```

(or set the `GEMINI_API_KEY` environment variable). Without a key everything runs locally.
Free tier: limited requests per minute and per day, and Google may use free-tier prompts to
improve its products. If Gemini errors or hits its quota, AREIS falls back to the local model.

### 6. Check everything

```powershell
.\.venv\Scripts\python.exe -m areis.doctor
```

## Run: the app

Double-click **`AREIS.lnk`**. A chat window opens; no console, no browser.

- The local model starts in the background; the **Local** pill in the top bar turns green when it's
  ready (~10–15 s). **Gemini** shows `on` once a key is in `config.toml`.
- Type and press Enter, or click the **mic** (or press **Ctrl+Space**), talk, and click it again.
- Each reply shows which model answered, how sure it was, and a card for anything it did
  (click a YouTube card to open the video again). **Details** shows the full routing/gating trace.
- Questions that need a yes get **Yes / No** buttons.
- The speaker button mutes spoken replies; the pencil button starts a new chat.
- Closing the window stops the local model (if the app started it) and frees the GPU memory.
- Problems are logged in `data\app.log`.

Pin it: drag `AREIS.lnk` to the taskbar or Start, or run
`powershell -ExecutionPolicy Bypass -File scripts\make-shortcut.ps1 -Desktop`.

## Run: terminal mode

Double-click **`AREIS.bat`** (or **`AREIS-debug.bat`** to see routing, gating and timings).

- If llama-server isn't running, it starts it hidden (log: `data\llama-server.log`), waits
  for the model to load (~15 s), then starts AREIS.
- When you type `quit` or close the window, it stops the server again, freeing the GPU memory.
  `AREIS.bat --keep-server` leaves it running so the next start is instant.
- If a server is already running (e.g. one you started yourself), it's reused and left alone.
- You never need to open `localhost:8080` in a browser. That page is llama-server's own chat
  demo; AREIS talks to the server in the background.

For a desktop shortcut: right-click `AREIS.bat` > Show more options > Send to > Desktop (create shortcut).

## Run: manually (two terminals)

Terminal 1: `.\.venv\Scripts\python.exe -m areis.server`, then in terminal 2:

```powershell
.\.venv\Scripts\python.exe -m areis --debug
```

- Type `play blinding lights by the weeknd on youtube` and press Enter, or
- press Enter on an empty line, say the command, press Enter again to stop recording.

One-shot: `.\.venv\Scripts\python.exe -m areis --text "play lofi hip hop on youtube"`

## Local, Gemini or Auto

The switch in the app's top bar (or say/type "use gemini", "go offline", "switch to auto"):

| Mode | What answers |
|---|---|
| **Auto** (default) | Quick commands -> local; open-ended/long/multi-step -> Gemini (rules below) |
| **Local** | Everything on this PC. Works with no internet. |
| **Gemini** | Everything goes to Gemini. |

Availability always wins over the mode. If Gemini has no internet, hits its quota, or doesn't
answer within `timeout_s` (20 s), AREIS answers with the local model, the reply says so
("Gemini unavailable (no connection) -> answered by Local"), and the top bar shows Gemini as
**unavailable**. For the next 60 s requests go straight to Local instead of waiting for Gemini again.
A background check every 20 s brings Gemini back as soon as it answers. The same works the other
way if the local model is down. Default mode for new sessions: `mode` under `[router]` in `config.toml`.

**Which Gemini model:** `gemini-3.5-flash-lite`. Measured on a free-tier key in Dec 2026, it
answers in 2–4 s with working tool calls. The full Flash models (`gemini-flash-latest`,
`gemini-3.5-flash`, `gemini-3.8-flash`) took 45–120 s or more, even with thinking set to minimal, so
every request timed out and fell back to Local. To try another model, change `model` and
run `python -m areis.doctor`.

## How routing works (Phase 2)

Rules in `areis/router.py`, checked in order:

1. `/cloud ...`, `ask gemini ...` or `think hard ...` forces Gemini; `/local ...` forces local.
2. No Gemini key: always local.
3. Needs judgement: starts with why / explain / how do... / what's the difference, or contains
   recommend, suggest, pick, choose, plan, write, summarize, "something good", "help me": **Gemini**.
4. Multi-step ("... and then ...", "after that"): **Gemini**.
5. More than 15 words: **Gemini**.
6. Anything else (short direct commands): **local**. That's faster, free and private.

Safety net: if the local model is down, calls a tool that doesn't exist, leaves out a required
argument, or claims it did something without calling a tool, the request is retried once on Gemini.
If Gemini fails, the request falls back to local.

## How confidence gating works (Phase 2)

Before any tool runs, `areis/gating.py` decides whether to act or to ask:

- Every tool call carries the model's own `confidence` (0 to 1). A 7B model says ~1.0 for almost
  everything, so each tool also has a **fixed ambiguity check**. For `play_youtube`, a query with
  no real title/artist words ("that song", "my favorite music") is capped at 30% confidence.
- Ambiguous, or confidence below `confidence_threshold` (0.6): it says how sure it is and asks a
  clarifying question. Your next message is taken as the answer. A message that starts like a new
  command ("play ...", "explain ...") replaces the question instead.
- **High-risk tools** (hard to undo: sending, deleting) always ask "Should I go ahead?" and run
  only on a yes. No tool is high-risk yet; email sending in Phase 4 will be.
- The model can also choose to ask (the `ask_user` tool, or a plain-text question).

## Try Phase 2

```powershell
.\.venv\Scripts\python.exe -m areis --debug
```

| Type | Expect |
|---|---|
| `play blinding lights by the weeknd on youtube` | `[route] local: short, direct command`, the video plays |
| `explain the difference between a process and a thread` | `[route] gemini: open-ended request`, a spoken answer |
| `pick something good to focus to and play it` | `[route] gemini`, Gemini picks a specific video and plays it |
| `play that song` | `[gate] ... ask (clarify)`, asks which song; answer `save your tears by the weeknd` and it plays |
| `/local explain recursion` / `/cloud play despacito` | forced brain |

Offline tests (no server, key or browser needed):

```powershell
.\.venv\Scripts\python.exe tests\test_offline.py
```

## How the correction loop works (Phase 3)

Everything AREIS does is written to `data/areis.db` (SQLite):

| Table | What's in it |
|---|---|
| `action_log` | every action it attempted: your words, which brain, the tool + arguments, outcome (`success` / `failed` / `wrong`), and whether it came from reasoning, a correction or a skill |
| `corrections` | an action you marked wrong, the right action, and a `failure_reason` tag: `wrong_target`, `wrong_app_focus`, `ambiguous_instruction` or `stale_state` |
| `skills` | a named action compiled from a correction that has worked twice |

**Marking something wrong.** Either press **"✗ Wrong? Show me the right one"** under the action in the app, type what it should have done and (optionally) why, or just say it right after the action:
"no, I meant the one by lionel richie", "wrong song, I wanted the live version", "that's wrong" (it then asks what it should have done). AREIS does the right action straight away, and saves the pair. It guesses the failure reason; you can change it in the Memory panel (the brain icon in the top bar).

**Before acting**, AREIS checks, in this order:
1. **Skills**: if your request matches a skill's trigger phrases, it runs it directly. No model is asked, so it's instant and works offline.
2. **Corrections**: if your request is the same request you corrected before (same key words, nothing new added), it replays the right action directly. Looser matches, and corrections tagged `wrong_app_focus` / `stale_state` (where blindly repeating could be wrong), are given to the model as a hint instead.
3. **Full reasoning**: the normal router and model path.

Why "nothing new added": after you correct `play hello` → Lionel Richie, `play hello please` and `put on hello` replay it, but `play hello by adele` goes to the model, because "adele" is new information that the stored action doesn't cover. Memory never overrides what you just said.

**Promotion.** Each time a correction is reused and you don't mark it wrong, it counts as a success. After **2 successes** it becomes a named skill (e.g. `play_hello_lionel_richie`), shown with a ★ badge. You can also run a skill by name: `/skill play_hello_lionel_richie`. If a skill does the wrong thing, correct it the same way: the skill is disabled and the new correction takes over.

Hard-to-undo tools still ask for a yes even when the action comes from memory. To make AREIS forget everything, close it and delete `data/areis.db`.

## Try Phase 3

In the app (or `python -m areis --debug`):

| Say / type | Expect |
|---|---|
| `play hello` | plays some "Hello" (probably Adele's) |
| `no, I meant the one by lionel richie` | plays Lionel Richie's Hello, badge "✓ correction saved" |
| `play hello please` | badge "Memory · ↺ from your correction", no model call (0 ms model time in Details) |
| `can you play hello` | same, plus "★ new skill · play_hello_lionel_richie" |
| `hello` | "⚡ skill · play_hello_lionel_richie" |
| `play hello by adele` | goes to the model and plays Adele: new information beats memory |

The Memory panel (brain icon) shows skills, corrections with their reason tags, and the recent action log.

Tests:

```powershell
.\.venv\Scripts\python.exe tests\test_memory.py
.\.venv\Scripts\python.exe tests\scenarios.py --modes local
```