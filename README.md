# ChatbotLlamaCPP

A simple Python CLI chatbot that loads a local **GGUF** model via
[`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python).

## Features

- Loads any local `.gguf` model.
- Supports **SenseNova-Loop** (`sensenova_loop` architecture) and
  **K2-Horizon** (`k2-horizon` architecture) GGUF text models when built with
  the included installer script.
- **Replies stream to the terminal** as they are generated, token by token.
- **Reasoning is never printed** — when the model thinks, the reasoning block is
  filtered out of the stream and only the final answer is shown.
- User-configurable **context length** (`n_ctx`) and **temperature**.
- **CPU by default** (`--gpu-layers 0`); pass `--gpu-layers N` to offload.
- **Thinking/reasoning can be toggled** (`--think true|false`) for models that
  support both modes (e.g. Qwen3), using the llama.cpp-compatible
  `enable_thinking` chat-template variable.
- Conversation **history is sent back to the model** so it remembers context.
- Chats are **persisted to disk** as JSON in `~/.chatbot_llamacpp/chats/`.
- A **new chat is opened by default**; create more chats anytime with `/new`.
- Saving can be **disabled at runtime** with `/nohistory`, or from the start
  with `--no-history`.

## Install

```bash
pip install -r requirements.txt
```

### SenseNova-Loop support

The upstream `llama-cpp-python` wheel does not yet include the `sensenova_loop`
architecture. To run SenseNova-Loop GGUFs (such as `SenseNova-Loop-9B`), build
`llama-cpp-python` from source against the validated llama.cpp revision with:

```bash
./scripts/install_llama_cpp_sensenova.sh
```

The script builds `llama-cpp-python` v0.3.38 with the `sensenova_loop`
implementation from llama.cpp PR #32588 (commit `2683845da`). It installs into
the active Python environment, so run it with the project virtualenv activated.
The script uses CMake/Ninja (installed into the environment automatically) and
produces a CPU build by default; pass `CMAKE_ARGS` to customize the build.

Then run a SenseNova-Loop model like any other GGUF:

```bash
python chatbot.py -m models/SenseNova-Loop-9B-Q4_K_M.gguf --ctx 4096 --temp 0.7
```

`--think true|false` / `/think` control SenseNova-Loop's reasoning mode via the
chat template's `enable_thinking` setting, and reasoning is still stripped from
the visible stream. This CLI handles text prompts; image input via an `mmproj`
projector is not implemented here.

### K2-Horizon support

The same installer script builds `llama-cpp-python` against a llama.cpp revision
that includes K2-Horizon (`k2-horizon`) architecture support (mainline llama.cpp
support merged in release `b11454`; the validated fork revision includes it).

K2-Horizon always thinks, so it uses a reasoning-effort setting instead of the
on/off `enable_thinking` switch:

```bash
python chatbot.py -m models/K2-Horizon-4B-Q4_K_M.gguf --ctx 32768 --temp 1.0 --effort high
```

- `--effort high|medium|low` (alias `--reasoning-effort`) sets K2-Horizon's
  `reasoning_effort` chat-template variable; `high` is the model default. Change
  it during a session with `/effort`. `--think` / `/think` do not disable
  K2-Horizon's reasoning and are ignored (with a note) for this architecture.
- Recommended sampling: `temperature=1.0` and `top_p=0.95` for 3.7B and larger;
  `temperature=0.6` for 0.9B. Give at least `32768` tokens of context/output
  budget so reasoning can finish before the answer starts.
- K2-Horizon wraps its reasoning in `<ifm|think>` / `<ifm|think_fast>` /
  `<ifm|think_faster>` tags. These are stripped from the visible stream, and only
  final answers are saved in chat history; the template's required assistant
  thinking field is supplied as empty when rendering history.

## Run

```bash
python chatbot.py --model /path/to/model.gguf
```

You will be prompted for context length and temperature (or pass `--ctx` / `--temp`).

```bash
python chatbot.py -m model.gguf --ctx 4096 --temp 0.7
```

### Disabling history

By default chats are saved to `~/.chatbot_llamacpp/chats/`. To keep a session
entirely off disk, start with `--no-history`:

```bash
python chatbot.py -m model.gguf --no-history
```

Nothing is written for the whole session (no new chat file is created). You can
also toggle this at any time during a session with the `/nohistory` command.

### Thinking / reasoning

For models that can both "think" and answer directly (Qwen3-style reasoning
models), control it with `--think`:

```bash
python chatbot.py -m model.gguf --think=false   # answer directly, no reasoning
python chatbot.py -m model.gguf --think=true    # allow the model to reason first
```

`--think` sets the chat template's `enable_thinking` variable, which is the
same switch llama.cpp's server exposes (`--chat-template-kwargs
'{"enable_thinking": false}'`). Models whose chat template does not define that
variable ignore it. If `--think` is omitted, the model's own default is used.
You can also toggle it mid-session with `/think`.

Either way the reasoning itself is **not printed**: while the model thinks, the
reply line shows a `(thinking...)` hint (on a terminal only), and the answer
starts streaming as soon as the model finishes thinking. Only the final answer —
with no reasoning and no tag markers — is stored in the chat history.

## In-chat commands

```
/new            Start a new chat
/list           List saved chats
/load <id>      Load a saved chat by id
/history        Show messages in current chat
/save           Force-save the current chat
/nohistory      Toggle saving chats to disk (on/off)
/temp <value>   Change temperature for subsequent replies
/think <value>  Enable/disable thinking (true/false), or show current state
/effort <level> Set K2-Horizon reasoning effort (high/medium/low), or show it
/help           Show help
/exit, /quit    Exit
```

Chats are saved automatically after each assistant reply. Use `/nohistory` to
disable all saving to disk for the session — while disabled, no chat file is
created or updated (existing saved chats are left untouched), and `/save` will
refuse to write until saving is re-enabled. Run `/nohistory` again (or
`/nohistory on`) to turn saving back on.
