<img src="snowy.png" alt="Snowy: a snowy owl on a branch, drawn in dots" width="240">

# Snowy 1.0

Snowy 1.0 is a computer-use model that works from screenshots alone and runs on a Mac.
It is trained to carry a whole task by itself: it reads the screen, keeps track of what it has found, picks the next action and
says where to click. No page source, accessibility tree or second "planner" model is involved.

It is the model behind [Hoot](https://hoot.computer), a personal assistant that does the work on your own
computer so your data stays there.

The weights are on Hugging Face: [hootcomputer/Snowy-1.0-GGUF](https://huggingface.co/hootcomputer/Snowy-1.0-GGUF).
This repository holds the runner, [`snowy.py`](snowy.py): one file that starts the model and lets it work on
your Mac.

> **Status: early release.** Benchmarks are in progress (see [Evaluation](#evaluation)).

| | |
|---|---|
| Architecture | mixture-of-experts vision-language model, 35B parameters, 3B active per token |
| What is released | full merged weights as a Q4 GGUF for llama.cpp (about 21 GB), plus the vision file (0.9 GB) |
| Input | task text, the earlier steps as text, one screenshot of the current screen |
| Output | a short piece of thinking, then one JSON action per step |
| Coordinates | 0-1000 grid, independent of the screenshot size |
| Runs on | Apple Silicon Mac with 24 GB memory |
| Speed | about 3 to 7 s per step on an M4 Max, one screenshot per step |
| Licence | Apache 2.0 |

## Run it

Two lines in the Terminal, then Snowy does the task on your Mac with the mouse and the keyboard:

```bash
brew install llama.cpp uv
uv run https://huggingface.co/hootcomputer/Snowy-1.0-GGUF/resolve/main/snowy.py "Open TextEdit and write a haiku about owls"
```

Put any task in the quotes, in plain words. You need an Apple Silicon Mac with 24 GB of memory and about 23 GB
of free disk.

- **The first run** downloads the model, and macOS asks you to let your terminal record the screen and control
  the computer (System Settings > Privacy & Security). Later runs skip both.
- **While it works** the screen edge glows and a caption shows what Snowy is thinking. The terminal window hides
  and comes back when Snowy is done or has a question.
- **To stop it** put the mouse in the top-left corner of the screen, or press Ctrl+C in the terminal. Moving the
  mouse pauses it.
- **It asks first** before a click that sends, deletes, buys or quits something, and before typing in a terminal.
  It never types into a password field.

Everything runs on your own machine. The model, the screenshots and what Snowy reads on your screen are not
sent anywhere.

<details>
<summary>Use the model from your own code</summary>

[`snowy.py`](snowy.py) is one readable file with the whole loop, and the easiest place to start. To call the
model yourself, start the server:

```bash
llama-server -hf hootcomputer/Snowy-1.0-GGUF -c 65536 -np 1 --jinja -ngl 999 --port 8089
```

It speaks the OpenAI chat API on `http://127.0.0.1:8089/v1`. One request is one step: the prompt (the `SYSTEM`
text near the top of `snowy.py`), the task, and a screenshot of the whole screen as it is now.

```python
import ast, base64, json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="local")
system = next(ast.literal_eval(n.value) for n in ast.parse(open("snowy.py").read()).body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SYSTEM")
shot = base64.b64encode(open("screen.jpg", "rb").read()).decode()   # the whole screen, 1280 pixels wide

messages = [
    {"role": "system", "content": system},
    {"role": "user", "content": [
        {"type": "text", "text": "TASK: Open TextEdit and write a haiku about owls\n"
                                 "FRONT APP: Finder\n"
                                 "STEP 1 OF 40.\n"
                                 "MEMORY:\n(no notes)\n"
                                 "What is the next action?"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{shot}"}},
    ]},
]
reply = client.chat.completions.create(
    model="snowy", messages=messages, temperature=0, max_tokens=8800,
    extra_body={"chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}},
).choices[0].message
step = json.loads(reply.content)
print(step["action"], step.get("target"), step.get("x"), step.get("y"))
```

Perform the action, take a new screenshot, and send the next turn in the same conversation. Keep the model's
earlier replies and thinking as text, and send only the newest screenshot:

```python
messages[-1]["content"] = messages[-1]["content"][0]["text"]        # earlier screenshots are not sent again
messages.append({"role": "assistant", "content": reply.content,
                 "reasoning_content": getattr(reply, "reasoning_content", "") or ""})
messages.append({"role": "user", "content": [
    {"type": "text", "text": "RESULT OF YOUR LAST ACTION: pressed cmd+space\n"
                             "FRONT APP: Finder\n"
                             "STEP 2 OF 40.\n"
                             "MEMORY:\n(no notes)\n"
                             "What is the next action?"},
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{new_shot}"}},
]})
```

Stop when the action is `answer`, `ask` or `blocked`. Positions are on a 0-1000 grid: multiply `x` by the
screen width and `y` by its height, then divide by 1000.

</details>

## What the model outputs

Each step is a short piece of thinking followed by one JSON action, for example:

```json
{"action": "click", "target": "the New Document button at the bottom of the file dialog", "x": 612, "y": 741}
```

Actions: `click`, `hover`, `drag`, `scroll`, `type`, `key` (keys and shortcuts), `gesture` (Mission Control,
show desktop, switch space and other trackpad gestures), `zoom` (look closely at part of the screen), `wait`,
notes it keeps during a task (`memory_add`, `memory_list`, `memory_update`, `memory_delete`), `ask` (a
question for you), `blocked` (stop and say why) and `answer`.

## Evaluation

**Benchmarks are in progress.** We will report, on this page:

- WebVoyager, and a second set on websites held out of training entirely;
- the same tasks for the base model and for other open models that act from screenshots alone, each run
  with its own official prompt and action format;
- time per step and per task on a Mac, since the model is meant to run locally;
- how CAPTCHAs and "verify you are human" pages were handled in each run.

Until then we publish no scores.

## Limitations

This is an early release. It works best on web tasks in English; desktop apps work too, with less
reliability. For long tasks, set a step limit (`--steps`) and check the result when it matters.

## Safe use

Snowy acts on a real computer, so treat it like handing someone your keyboard. The runner asks before clicks
that send, pay, delete or quit, never types passwords, and stops at CAPTCHAs instead of trying to pass them.
Keep an eye on it for anything that matters. It should not be used to get around site protections, to create
accounts in bulk, or to act on accounts without their owner's consent.

## Licence

The code in this repository is released under the [Apache License 2.0](LICENSE). The model weights are also
Apache 2.0; see the [model page](https://huggingface.co/hootcomputer/Snowy-1.0-GGUF) for their notice.
