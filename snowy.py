# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27", "pillow", "pyobjc-framework-Quartz", "pyobjc-framework-ApplicationServices",
#                 "pyobjc-framework-Cocoa"]
# ///
"""Snowy: give it a task in plain words and it does the task on your Mac, with the mouse and the keyboard.

    uv run snowy.py "Open TextEdit and write a haiku about owls"

What happens: the Snowy model is started on this machine with llama.cpp (the first run downloads it), and the model
works one step at a time: it looks at a screenshot of the main display, replies with one action (a click, some
typing, a shortcut, a scroll, a trackpad gesture ...), and this script does it. A glowing screen edge shows while
Snowy has the screen. Nothing leaves this computer except what the apps it uses send themselves.

It uses your REAL Mac (your files and the apps you are signed in to), so:
  - To stop it: move the mouse into the top-left corner of the screen, or press Ctrl+C in this terminal, or run
    `touch ~/.snowy/stop` in another one.
  - Moving the mouse pauses it; it goes on when the mouse has been still for a few seconds.
  - Risky clicks and keys (send, delete, buy, pay, submit, post, quit, empty trash, log out ...) wait for your yes in
    this terminal. With no terminal to ask in, they are refused.
  - It never types into a password field, never types in Keychain Access, Passwords, Script Editor or Automator, and
    never acts on the lock screen.

Needs: an Apple Silicon Mac with 24 GB of memory, llama.cpp and uv (`brew install llama.cpp uv`), and two permissions
for the terminal app you run it from: Screen Recording and Accessibility (System Settings > Privacy & Security).
Licence: Apache 2.0.
"""
import argparse, asyncio, base64, io, json, math, os, re, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path

import httpx
import Quartz
import ApplicationServices as AS
from PIL import Image, ImageChops, ImageStat

REPO = "hootcomputer/Snowy-1.0-GGUF"
PORT = 8089
OUT_W = 1280                     # screenshots go to the model 1280 wide
THINK = os.environ.get("SNOWY_THINK") != "off"   # the model thinks before each action (SNOWY_THINK=off: faster tests)
THINK_CAP = 8000                 # tokens of thinking before the step is asked again (see decide)
HISTORY_TOKENS = 39000           # past this many prompt tokens, the oldest steps leave the conversation
REPEAT_TIMES, REPEAT_MIN_CHARS, HISTORY_THINK_CHARS = 3, 40, 3000
LOOP_SAME, LOOP_CYCLES = 5, 4
NO_USER_REPLY = "I can't add anything to what the task says."
STOP_FILE = Path.home() / ".snowy" / "stop"
MOVED = "the user moved the mouse"
OVERLAY_ARG = "--snowy-overlay"  # this file run again with this argument is the glowing screen edge (see overlay_main)

SYSTEM = """You operate a Mac computer by looking at screenshots of its screen. The first turn gives the task. \
Each turn you get the result of your last action and a screenshot of the whole screen (with the mouse pointer). \
Reply with exactly one JSON object and nothing else:
{"action": "<action>", ...}
Actions:
  {"action": "click", "target": "<the element to click: its visible text, kind and place>", "x": X, "y": Y}
  {"action": "hover", "target": "<the element to rest the mouse on>", "x": X, "y": Y}   moves the mouse there without clicking
  {"action": "drag", "target": "<the item or handle to press>", "to": "<the place to release it>", "x": X, "y": Y, "x2": X2, "y2": Y2}
  {"action": "scroll", "direction": "down|up|left|right", "target": "<the window, list or panel under the mouse>", "x": X, "y": Y, "by": D}
  {"action": "type", "text": "..."}   types the text at the keyboard focus (what is already there stays)
  {"action": "key", "keys": "<a key or shortcut, e.g. Return, Escape, Tab, Delete, Up, F5, cmd+space, cmd+shift+4>"}
  {"action": "gesture", "name": "mission_control|app_windows|show_desktop|next_space|prev_space|apps|zoom_in|zoom_out|back|forward"}
  {"action": "zoom", "target": "<the area to look at closely>", "x": X, "y": Y}   the next screenshot shows that area enlarged 2x
  {"action": "memory_add", "text": "<a note>"}   saves a note; the result gives its id
  {"action": "memory_list"}   the saved notes come back as the result
  {"action": "memory_update", "id": N, "text": "<the new text>"}   replaces note N
  {"action": "memory_delete", "id": N}   removes note N
  {"action": "wait", "seconds": N}
  {"action": "ask", "text": "<one question for the user>"}   the user's reply comes back as the result
  {"action": "blocked", "text": "<what stops the task from being completed, and what you did find>"}   ends the run without an answer
  {"action": "answer", "text": "<the final answer, specific and complete>"}
Rules:
- A click can use another button or several presses: add "button": "right" or "middle", and "count": 2 (double-click) or 3 (triple-click).
- A click, drag or scroll can hold modifier keys: add "mods": ["cmd", "shift", "option", "ctrl"].
- Shortcut keys are joined with "+": cmd, shift, option, ctrl, fn, then the key.
- Gestures are the trackpad's: mission_control (all windows), app_windows (this app's windows), show_desktop, \
next_space / prev_space (swipe between desktops), apps (the app launcher), zoom_in / zoom_out (pinch), back / forward \
(two-finger swipe).
- "by" in a scroll is optional: how far the content moves, on the same 0-1000 grid as the screenshot. Without it, a \
sideways scroll moves a third of the area and an up/down scroll most of it.
- After a zoom, the next screenshot shows that area enlarged 2x and your x, y refer to the zoomed view; the zoom ends \
after the next action.
- A wait lasts 2 seconds unless "seconds" says otherwise (up to 30).
- Never type a password or a security code: ask the user to do it. Do not buy anything or send messages, emails or \
posts unless the task asks for it. Never try to solve or get past a CAPTCHA or "verify you are human" check.
- Saved notes are shown at every turn under MEMORY, with their ids (this task only).
- Each turn shows STEP n OF N. On the last step only answer or blocked is accepted.
- Your earlier thinking and replies, and the result of each action, stay in this conversation, in order; earlier \
screenshots are not shown again.
Coordinates x, y are on a 0-1000 grid: (0,0) is the top-left corner of the screen, (1000,1000) the bottom-right."""

# ---------------------------------------------------------------- the notes the model keeps during one task

MEMORY: dict[int, str] = {}      # note id -> text (this run only)
MEMORY_NEXT = 1
MEMORY_MAX = 600                 # characters per note


def memory_text() -> str:
    return "\n".join(f"[{i}] {t}" for i, t in sorted(MEMORY.items())) or "(no notes)"


def memory_act(a: dict) -> str:
    """Create, read, update or delete one note."""
    global MEMORY_NEXT
    kind = a.get("action")
    if kind == "memory_list":
        return memory_text()
    text = str(a.get("text") or "").strip()[:MEMORY_MAX]
    if kind == "memory_add":
        if not text:
            return "not done: memory_add needs text"
        MEMORY[MEMORY_NEXT] = text
        out = f"saved note {MEMORY_NEXT}"
        MEMORY_NEXT += 1
    else:
        try:
            nid = int(a.get("id"))
        except (TypeError, ValueError):
            return f"not done: {kind} needs the id of a note"
        if nid not in MEMORY:
            return f"not done: there is no note {nid}; the notes are: {memory_text()}"
        if kind == "memory_update":
            if not text:
                return "not done: memory_update needs text"
            MEMORY[nid] = text
            out = f"updated note {nid}"
        else:
            del MEMORY[nid]
            out = f"deleted note {nid}"
    return out


# ---------------------------------------------------------------- what needs a yes, and what is never done

DENY_TYPING_APPS = {"Keychain Access", "Passwords", "Script Editor", "Automator"}
# What is typed in a terminal runs as a command, so typing or keys there need a yes each time.
TERMINAL_APPS = {"Terminal", "iTerm2", "iTerm", "Warp", "Ghostty", "kitty", "Alacritty", "WezTerm", "wezterm-gui",
                 "Hyper", "Tabby"}
RISKY = re.compile(r"\b(send|delete|remove|erase|buy|pay|purchase|checkout|place order|order now|submit|post|publish|"
                   r"transfer|uninstall|shut ?down|restart|log ?out|sign ?out|empty trash|move to trash|move to bin|"
                   r"discard|overwrite|replace all|wipe|reset)\b", re.I)
WHERE = re.compile(r"\(.*?\)|\b(next to|left of|right of|near|beside|below|above|under|over|inside|within|in the|on the|"
                   r"at the|of the|from the|to the|after|before|between)\b.*", re.I | re.S)


def risky(target: str) -> bool:
    """The thing clicked is a risky control (Send, Delete, Buy, Empty Trash ...). Only its name counts, not where it
    is: "the TextEdit icon just left of the Trash" or "the Format menu" are not risky."""
    return bool(RISKY.search(WHERE.sub(" ", re.sub(r"\bbest buy\b", " ", target, flags=re.I))))   # the shop's name


RISKY_KEYS = {"cmd+delete", "cmd+backspace", "shift+cmd+delete", "shift+cmd+backspace", "option+cmd+delete",   # as
              "option+shift+cmd+delete", "ctrl+cmd+q", "shift+cmd+q", "option+shift+cmd+q"}   # parse_keys writes them
CHANGE_KEYS = {"cmd+q", "option+cmd+q"}   # quitting an app loses its windows: asks too


# ---------------------------------------------------------------- the screen

def screen_points() -> tuple[float, float]:
    b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    return b.size.width, b.size.height


def capture() -> Image.Image:
    """The main display at full (Retina) resolution, with the mouse pointer drawn in."""
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        subprocess.run(["screencapture", "-x", "-C", "-m", "-t", "png", f.name], check=True, timeout=20)
        return Image.open(f.name).convert("RGB")


def view(full: Image.Image, zoom: tuple | None) -> Image.Image:
    """What the model sees: the whole screen, or the zoom box (in points) cut from the full image, OUT_W wide."""
    sw, sh = screen_points()
    img = full
    if zoom:
        k = full.width / sw
        x0, y0, w, h = zoom
        img = full.crop((int(x0 * k), int(y0 * k), int((x0 + w) * k), int((y0 + h) * k)))
    return img.resize((OUT_W, round(OUT_W * sh / sw)), Image.LANCZOS)


def jpeg_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def quick_gray(scale: int = 4) -> Image.Image | None:
    """The main display, quarter size and grayscale, without the mouse pointer (~35 ms): for noticing changes, never
    shown to the model. None when the capture fails."""
    try:
        cg = Quartz.CGDisplayCreateImage(Quartz.CGMainDisplayID())
        if cg is None:
            return None
        w, h = Quartz.CGImageGetWidth(cg) // scale, Quartz.CGImageGetHeight(cg) // scale
        ctx = Quartz.CGBitmapContextCreate(None, w, h, 8, w, Quartz.CGColorSpaceCreateDeviceGray(), Quartz.kCGImageAlphaNone)
        Quartz.CGContextSetInterpolationQuality(ctx, Quartz.kCGInterpolationLow)
        Quartz.CGContextDrawImage(ctx, Quartz.CGRectMake(0, 0, w, h), cg)
        out = Quartz.CGBitmapContextCreateImage(ctx)
        data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(out))
        return Image.frombytes("L", (w, h), bytes(data), "raw", "L", Quartz.CGImageGetBytesPerRow(out))
    except Exception:
        return None


def menu_rows(g: Image.Image) -> int:
    """quick_gray rows covering the menu bar (its clock and status icons change on their own): the top 40 points."""
    return int(40 * g.height / screen_points()[1]) if g is not None else 0


def screen_small(img: Image.Image) -> bytes:
    """What is on screen, tiny and grayscale (for the loop stop)."""
    return img.convert("L").resize((64, 40), Image.BILINEAR).tobytes()


def windows_sig() -> str:
    """The window layout: each visible window's app, title and place, front to back."""
    ws = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements, Quartz.kCGNullWindowID)
    out = []
    for w in ws or []:
        if w.get("kCGWindowLayer") != 0:
            continue
        b = w.get("kCGWindowBounds") or {}
        out.append(f"{w.get('kCGWindowOwnerName')}|{w.get('kCGWindowName')}|"
                   + ",".join(str(round(float(b.get(k, 0)) / 10)) for k in ("X", "Y", "Width", "Height")))
    return "\n".join(out)


def pixel_diff(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def same_screen(h1: tuple, h2: tuple) -> bool:
    """(screen_small, windows_sig, action kind) of two steps show the same screen: the same window layout and nearly
    the same picture. A scroll must leave the picture almost unchanged (scrolling through a list is progress); for
    other actions a moving wallpaper, a video or a clock may change the picture somewhat."""
    if h1[1] != h2[1]:
        return False
    return pixel_diff(h1[0], h2[0]) < (6 if h1[2] in ("scroll", "drag", "wait", "zoom") else 20)


def loop_found(hist: list) -> str:
    """'' or what repeats: the same action on the same screen LOOP_SAME times, or a 2-3 step cycle LOOP_CYCLES
    times. hist: ((screen_small, windows_sig, kind), action signature) per step."""
    n = LOOP_SAME
    if len(hist) >= n and len({s for _, s in hist[-n:]}) == 1 and all(same_screen(hist[-1][0], h[0]) for h in hist[-n:]):
        return f"same action on the same screen {n} times"
    for k in (2, 3, 4, 5):           # desktop cycles run longer (close, reopen, type, click): 4-5 steps, 3 rounds
        c = LOOP_CYCLES if k <= 3 else 3
        m = k * c
        if len(hist) >= m and len({s for _, s in hist[-k:]}) == k and all(
                hist[-m + i][1] == hist[-m + i % k][1] and same_screen(hist[-m + i][0], hist[-m + i % k][0])
                for i in range(m)):
            return f"a cycle of {k} actions repeated {c} times on the same screens"
    return ""


def locked() -> bool:
    """The Mac shows its lock / login screen: Snowy never acts there."""
    d = Quartz.CGSessionCopyCurrentDictionary() or {}
    return bool(d.get("CGSSessionScreenIsLocked")) or not d.get("kCGSSessionOnConsoleKey", True)


def to_points(a: dict, zoom: tuple | None, kx="x", ky="y") -> tuple[float, float]:
    """The model's x, y (0-1000 grid; of the screen, or of the zoom box) -> screen points."""
    sw, sh = screen_points()
    x, y = float(a.get(kx, 500)), float(a.get(ky, 500))
    x0, y0, w, h = zoom or (0, 0, sw, sh)
    return (min(max(x0 + x * w / 1000, 3), sw - 3), min(max(y0 + y * h / 1000, 3), sh - 3))   # never the stop corner


def zoom_box(px: float, py: float) -> tuple:
    """Half the screen in each direction, centred on the point, kept on the screen."""
    sw, sh = screen_points()
    w, h = sw / 2, sh / 2
    return (min(max(px - w / 2, 0), sw - w), min(max(py - h / 2, 0), sh - h), w, h)


def front_app() -> str:
    ws = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements, Quartz.kCGNullWindowID)
    return next((str(w.get("kCGWindowOwnerName")) for w in ws or [] if w.get("kCGWindowLayer") == 0), "")


def focus_is_password() -> bool:
    """The keyboard focus is a secure (password) text field, by the accessibility API (works for web pages too)."""
    try:
        err, el = AS.AXUIElementCopyAttributeValue(AS.AXUIElementCreateSystemWide(), AS.kAXFocusedUIElementAttribute, None)
        if err or el is None:
            return False
        err, sub = AS.AXUIElementCopyAttributeValue(el, AS.kAXSubroleAttribute, None)
        return not err and sub == "AXSecureTextField"
    except Exception:
        return False


# ---------------------------------------------------------------- mouse and keyboard

FLAGS = {"cmd": Quartz.kCGEventFlagMaskCommand, "shift": Quartz.kCGEventFlagMaskShift,
         "option": Quartz.kCGEventFlagMaskAlternate, "ctrl": Quartz.kCGEventFlagMaskControl,
         "fn": Quartz.kCGEventFlagMaskSecondaryFn}
MOD_NAMES = {"cmd": "cmd", "command": "cmd", "⌘": "cmd", "meta": "cmd", "super": "cmd", "win": "cmd",
             "shift": "shift", "⇧": "shift", "option": "option", "opt": "option", "alt": "option", "⌥": "option",
             "ctrl": "ctrl", "control": "ctrl", "⌃": "ctrl", "fn": "fn"}
KEYCODES = {**{c: k for c, k in zip("asdfhgzxcv", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])},
            "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21,
            "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32,
            "[": 33, "i": 34, "p": 35, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44,
            "n": 45, "m": 46, ".": 47, "`": 50,
            "return": 36, "enter": 36, "tab": 48, "space": 49, "delete": 51, "backspace": 51, "escape": 53,
            "esc": 53, "forwarddelete": 117, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
            "left": 123, "right": 124, "down": 125, "up": 126, "arrowleft": 123, "arrowright": 124,
            "arrowdown": 125, "arrowup": 126, "capslock": 57,
            "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100, "f9": 101,
            "f10": 109, "f11": 103, "f12": 111, "plus": 24, "minus": 27}


def post(ev):
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def mouse_at() -> tuple[float, float]:
    p = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    return p.x, p.y


def mods_mask(mods) -> int:
    m = 0
    for x in mods or []:
        name = MOD_NAMES.get(str(x).lower().strip())
        if name:
            m |= FLAGS[name]
    return m


def move(x, y, drag_button=None, mask=0):
    kind = {None: Quartz.kCGEventMouseMoved, "left": Quartz.kCGEventLeftMouseDragged,
            "right": Quartz.kCGEventRightMouseDragged}[drag_button]
    ev = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventSetFlags(ev, mask)
    post(ev)


def glide(x0, y0, x1, y1, n=12, drag_button=None, mask=0, dt=0.012):
    for i in range(1, n + 1):
        move(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, drag_button, mask)
        time.sleep(dt)


BUTTONS = {"left": (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGMouseButtonLeft),
           "right": (Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp, Quartz.kCGMouseButtonRight),
           "middle": (Quartz.kCGEventOtherMouseDown, Quartz.kCGEventOtherMouseUp, Quartz.kCGMouseButtonCenter)}


def click(x, y, button="left", count=1, mask=0):
    down, up, btn = BUTTONS.get(button, BUTTONS["left"])
    # one jump, not a glide: a glide's in-between points pass over other menu items, and macOS then closes an
    # open submenu before the click lands
    move(x, y, mask=mask)
    time.sleep(0.05)
    for i in range(1, count + 1):
        for kind in (down, up):
            ev = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), btn)
            Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventClickState, i)
            Quartz.CGEventSetFlags(ev, mask)
            post(ev)
            time.sleep(0.03)
        time.sleep(0.06)


def drag(x0, y0, x1, y1, mask=0):
    glide(*mouse_at(), x0, y0, n=8)
    ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (x0, y0), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventSetFlags(ev, mask)
    post(ev)
    time.sleep(0.15)                               # a press long enough for apps to start a drag
    glide(x0, y0, x1, y1, n=30, drag_button="left", mask=mask, dt=0.015)
    time.sleep(0.15)
    ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (x1, y1), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventSetFlags(ev, mask)
    post(ev)


def scroll(x, y, dx_pts, dy_pts, mask=0):
    """dy_pts > 0 moves the content up (shows what is below), like scrolling down."""
    glide(*mouse_at(), x, y, n=6)
    steps = max(1, int(max(abs(dx_pts), abs(dy_pts)) // 40))
    for _ in range(steps):
        ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 2,
                                                  int(-dy_pts / steps), int(-dx_pts / steps))
        Quartz.CGEventSetFlags(ev, mask)
        post(ev)
        time.sleep(0.012)


SCROLL_PROBE = 120                                  # points sent first, to see what the wheel does at that spot
SCROLL_TRY_X = (0.80, 0.20, 0.65, 0.35, 0.92, 0.08)  # other columns of the screen to try, as shares of its width
SCROLL_SPOT = {}                                    # front app -> the column share where a scroll last had to be moved to


def scroll_kind(before, after, x_frac: float, rows: int) -> str:
    """What a vertical scroll did to the band of the screen around x_frac, from two quick_gray captures:
    'still' (nothing changed), 'moved' (the band slid up or down as a whole: a page or a list scrolled) or 'other'
    (it changed some other way: a map zoomed, a carousel turned). rows: the most the content can have slid, in
    capture rows. 'still' when a capture is missing."""
    if before is None or after is None or before.size != after.size:
        return "still"
    w, h = before.size
    box = (max(0, int((x_frac - 0.06) * w)), menu_rows(before), min(w, int((x_frac + 0.06) * w)), h)
    a, b = before.crop(box), after.crop(box)
    per_row = ImageChops.difference(a, b).resize((1, a.height), Image.BOX).tobytes()
    changed = [i for i, v in enumerate(per_row) if v > 2]
    if len(changed) < 4:
        return "still"
    top, bottom = changed[0], changed[-1] + 1          # the part that changed; a fixed header above it is left out
    a, b = a.crop((0, top, a.width, bottom)), b.crop((0, top, b.width, bottom))
    if ImageStat.Stat(ImageChops.difference(a, b)).mean[0] < 0.6:
        return "still"

    def slide(lo: int, hi: int):
        """For rows lo..hi of the changed part: (how much of the change the best slide leaves, that slide in rows)."""
        p, q = a.crop((0, lo, a.width, hi)), b.crop((0, lo, b.width, hi))
        diff = lambda s: ImageStat.Stat(ImageChops.difference(      # after == before slid by s rows (s > 0: content went up)
            p.crop((0, max(s, 0), p.width, p.height + min(s, 0))), q.crop((0, max(-s, 0), q.width, q.height - max(s, 0))))).mean[0]
        d0 = diff(0)
        if d0 < 0.6:
            return None
        reach = min(int(rows * 1.3) + 2, p.height - 8)
        return min(((diff(s) / d0, s) for s in range(-reach, reach + 1) if s), default=(1.0, 0))

    # A page that scrolled slid as a whole: one slide explains most of the change, and the upper and the lower half
    # agree on it. A map that zoomed does neither (around the pointer its two halves move apart).
    whole = slide(0, a.height)
    if whole is None or whole[0] >= 0.6:
        return "other"
    mid = a.height // 2
    halves = [x for x in (slide(0, mid), slide(mid, a.height)) if x is not None] if mid > 3 * rows else []
    return "moved" if all(abs(x[1] - whole[1]) <= 3 for x in halves if x[0] < 0.6) else "other"


def scroll_checked(x, y, dy_pts, mask=0) -> str:
    """A vertical scroll that checks it scrolled something (with the pointer over a map, the wheel zooms the map
    step after step while the list beside it never moves). A short scroll goes first; if the content there slid, the
    rest follows. If it changed some other way, the short scroll is taken back and the same is tried in other
    columns of the screen at the same height; the column that worked is used first next time in that app. Returns
    '' or, when no column scrolled, a sentence for the model."""
    sw, sh = screen_points()
    app = front_app()
    probe = max(-SCROLL_PROBE, min(SCROLL_PROBE, dy_pts))
    if abs(dy_pts) < 40:
        scroll(x, y, 0, dy_pts, mask)
        return ""
    spots = [x / sw] + [f for f in SCROLL_TRY_X if abs(f - x / sw) > 0.1]
    if app in SCROLL_SPOT:
        spots = [SCROLL_SPOT[app]] + [f for f in spots if abs(f - SCROLL_SPOT[app]) > 0.1]
    for i, f in enumerate(spots):
        before = quick_gray()
        scroll(f * sw, y, 0, probe, mask)
        time.sleep(0.3)
        kind = scroll_kind(before, quick_gray(), f, int(abs(probe) * (before.height if before else 0) / sh))
        if kind == "other":
            scroll(f * sw, y, 0, -probe, mask)          # take it back (a map zooms back in), then look elsewhere
            time.sleep(0.5)
            SCROLL_SPOT.pop(app, None)
            continue
        if kind == "moved" and i:
            SCROLL_SPOT[app] = f
        if kind == "moved" or i == 0:
            if dy_pts != probe:                         # 'still' at the first spot: the end of the page, as before
                scroll(f * sw, y, 0, dy_pts - probe, mask)
            return ""
    return ("The scroll was not done: where the pointer was, the scroll wheel changes that part of the page itself "
            "(a map zooms, for example) instead of scrolling the page, and no other part of the screen scrolled.")


def parse_keys(spec: str) -> tuple[int, int, str]:
    """'cmd+shift+4' -> (keycode, flags mask, normalised 'cmd+shift+4'). Raises ValueError for an unknown key."""
    parts = [p for p in re.split(r"\s*\+\s*", spec.strip()) if p] or [spec]
    if spec.strip() == "+":
        parts = ["plus"]
    mods, key = [], None
    for p in parts:
        low = p.lower()
        if low in MOD_NAMES and len(parts) > 1:
            mods.append(MOD_NAMES[low])
        else:
            key = low.replace(" ", "")
    if key is None:
        raise ValueError(f"no key in {spec!r}")
    code = KEYCODES.get(key)
    if code is None:
        raise ValueError(f"unknown key {key!r}")
    mods = sorted(set(mods), key=["ctrl", "option", "shift", "cmd", "fn"].index)
    return code, mods_mask(mods), "+".join(mods + [key])


MOD_KEYCODES = {"cmd": 55, "shift": 56, "option": 58, "ctrl": 59, "fn": 63}


def press(code: int, mask: int = 0):
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(None, code, down)
        Quartz.CGEventSetFlags(ev, mask)
        post(ev)
        time.sleep(0.03)
    # A shortcut's flags stay "held" in macOS after its key-up, and later events made without flags inherit them:
    # after cmd+[ every click was a cmd-click. Release the modifier keys so the system state is clean again, for
    # our events and for the user's own clicks.
    for name, bit in FLAGS.items():
        if mask & bit:
            ev = Quartz.CGEventCreateKeyboardEvent(None, MOD_KEYCODES[name], False)
            Quartz.CGEventSetFlags(ev, 0)
            post(ev)
    if mask:
        time.sleep(0.03)


def type_text(text: str):
    """Types any text (emoji, accents) as unicode key events; newlines and tabs as Return / Tab."""
    for chunk in re.split(r"(\n|\t)", text):
        if chunk == "\n":
            press(36)
        elif chunk == "\t":
            press(48)
        else:
            for i in range(0, len(chunk), 16):
                part = chunk[i:i + 16]
                for down in (True, False):
                    ev = Quartz.CGEventCreateKeyboardEvent(None, 0, down)
                    Quartz.CGEventSetFlags(ev, 0)
                    Quartz.CGEventKeyboardSetUnicodeString(ev, len(part.encode("utf-16-le")) // 2, part)
                    post(ev)
                time.sleep(0.02)


MC = "/System/Applications/Mission Control.app/Contents/MacOS/Mission Control"
APPS = "Apps" if Path("/System/Applications/Apps.app").exists() else "Launchpad"   # the app launcher's name by macOS version
GESTURES = {   # name -> how macOS does it without the trackpad
    "mission_control": ("run", [MC]),
    "show_desktop": ("run", [MC, "1"]),
    "app_windows": ("run", [MC, "2"]),
    "next_space": ("key", "ctrl+right"),
    "prev_space": ("key", "ctrl+left"),
    "apps": ("run", ["open", "-a", APPS]),
    "zoom_in": ("key", "cmd+="),
    "zoom_out": ("key", "cmd+-"),
    "back": ("key", "cmd+["),
    "forward": ("key", "cmd+]"),
}
GESTURE_ALIASES = {"launchpad": "apps", "expose": "app_windows", "app_expose": "app_windows", "pinch_out": "zoom_in",
                   "pinch_in": "zoom_out", "swipe_left": "next_space", "swipe_right": "prev_space",
                   "desktop": "show_desktop", "spaces": "mission_control"}


# ---------------------------------------------------------------- the model's reply

def _coords(a: dict, text: str) -> dict:
    """Models put the point in different shapes: x/y, "coordinate": [x, y], "point"/"position", or x=.. y=.. text."""
    if isinstance(a.get("action"), dict):                     # {"action": {"click": 535, "y": 267}}
        inner = a.pop("action")
        name = inner["action"] if isinstance(inner.get("action"), str) else \
            next((k for k in inner if k not in ("x", "y")), "click")
        inner = {k: v for k, v in inner.items() if k != "action"}
        a["action"] = name
        if isinstance(inner.get(name), (int, float)):
            a.setdefault("x", inner[name])
        a.update({k: v for k, v in inner.items() if k != name})
    if a.get("action") in ("click",) and not ("x" in a and "y" in a):
        for k in ("coordinate", "coordinates", "point", "position", "xy"):
            v = a.get(k)
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                a["x"], a["y"] = v[0], v[1]
                return a
        m = (re.search(r'"x"\s*:\s*(-?[\d.]+)\D+?"y"\s*:\s*(-?[\d.]+)', text)
             or re.search(r'"x"\s*:\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)', text)        # "x": 383, 588
             or re.search(r'\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', text)
             or re.search(r'x\s*=\s*(-?[\d.]+)\D+?y\s*=\s*(-?[\d.]+)', text))
        if m:
            a["x"], a["y"] = float(m.group(1)), float(m.group(2))
        else:
            a["raw"] = text[:300]
    return a


def parse(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for m in reversed(list(re.finditer(r"\{.*\}", text, flags=re.S))):
        try:
            return _coords(json.loads(m.group(0)), text)
        except ValueError:
            pass
    dec = json.JSONDecoder()                       # first complete object, ignoring trailing junk (e.g. a stray "}")
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
            if isinstance(obj, dict) and "action" in obj:
                return _coords(obj, text)
        except ValueError:
            pass
    m = re.search(r'"action"\s*:\s*"(\w+)"', text)
    if m and m.group(1) in ("answer", "blocked", "ask"):       # cut off by the token limit: keep the text so far
        t = re.search(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)', text, flags=re.S)
        if t and t.group(1).strip():
            try:
                got = json.loads('"' + t.group(1).rstrip("\\") + '"', strict=False)
            except ValueError:
                got = t.group(1)
            return {"action": m.group(1), "text": got, "cut_off": True}
    return _coords({"action": m.group(1)}, text) if m else {"action": "invalid", "raw": text[:300]}


def normalise(a: dict) -> dict:
    """Near-miss shapes of an action -> the names used here."""
    act = a.get("action")
    if act in ("click", "hover", "scroll", "drag", "zoom") and "x" not in a and isinstance(a.get("target"), (int, float)):
        a["x"], a["target"] = a["target"], ""          # {"action": "click", "target": 544, "y": 475}
    if act == "move":
        a["action"] = "hover"
    if act in ("double_click", "doubleclick", "double-click"):
        a["action"], a["count"] = "click", 2
    if act == "right_click":
        a["action"], a["button"] = "click", "right"
    if a.get("action") == "click" and a.get("double"):
        a["count"] = 2
    if a.get("action") == "key" and "keys" not in a:
        a["keys"] = a.get("key") or "Return"
    if act == "back":                                 # the browser habit: the back gesture does it
        a.clear()
        a.update({"action": "gesture", "name": "back"})
    if a.get("action") == "gesture":
        n = str(a.get("name") or "").lower().replace(" ", "_").replace("-", "_")
        a["name"] = GESTURE_ALIASES.get(n, n)
    if isinstance(a.get("mods"), str):
        a["mods"] = [m for m in re.split(r"[+, ]+", a["mods"]) if m]
    return a


def said(a: dict) -> str:
    """One step in plain words (no coordinates): what is shown back to the model as the result."""
    act, t = a.get("action"), str(a.get("target") or "").strip()
    on = f" {t}" if t else " a point on the screen"
    mods = f" holding {'+'.join(a['mods'])}" if a.get("mods") else ""
    if act == "click":
        n = int(a.get("count") or 1)
        kind = {2: "double-clicked", 3: "triple-clicked"}.get(n, "clicked")
        if a.get("button") in ("right", "middle"):
            kind = f"{a['button']}-clicked" if n == 1 else f"{a['button']}-{kind}"
        return kind + on + mods
    if act == "hover":
        return "moved the mouse to" + on
    if act == "drag":
        return f"dragged {t or 'something'} to {a.get('to') or 'another place'}{mods}"
    if act == "scroll":
        return f"scrolled {a.get('direction', 'down')}" + (f" on {t}" if t else "") + (f" by {a['by']}" if "by" in a else "") + mods
    if act == "type":
        return f'typed "{a.get("text", "")}"'
    if act == "key":
        return f"pressed {a.get('keys') or a.get('key')}"
    if act == "gesture":
        return f"did the {a.get('name')} gesture"
    if act == "zoom":
        return "zoomed in on" + (f" {t}" if t else " part of the screen")
    if act == "wait":
        return "waited" + (f" {a['seconds']} seconds" if a.get("seconds") else "")
    if act == "ask":
        return f'asked the user "{a.get("text", "")}"'
    if act == "memory_add":
        return f'saved a note: "{a.get("text", "")}"'
    if act == "memory_update":
        return f'updated note {a.get("id")}: "{a.get("text", "")}"'
    if act == "memory_delete":
        return f"deleted note {a.get('id')}"
    if act == "memory_list":
        return "listed the notes"
    return f"{act or 'an unreadable action'}"


# ---------------------------------------------------------------- the model call

def first_repeat(text: str, times: int = 0) -> int:
    """Where the thinking starts going round: the position of the TIMES-th copy of a sentence of at least
    REPEAT_MIN_CHARS characters (-1 when none). The text before that copy is kept."""
    times = times or REPEAT_TIMES
    seen: dict[str, int] = {}
    for m in re.finditer(r"[^.!?\n]+[.!?]?", text):
        s = re.sub(r"\s+", " ", m.group(0)).strip().lower()
        if len(s) < REPEAT_MIN_CHARS:
            continue
        seen[s] = seen.get(s, 0) + 1
        if seen[s] >= times:
            return m.start()
    return -1


def trim_thought(text: str) -> str:
    """A thought as kept in the history: up to its first repeated sentence (second copy), at most HISTORY_THINK_CHARS."""
    text = text.strip()
    cut = first_repeat(text, 2)
    if cut > 0:
        text = text[:cut].rstrip()
    if len(text) > HISTORY_THINK_CHARS:
        text = text[:HISTORY_THINK_CHARS]
        end = max(text.rfind(". "), text.rfind(".\n"))
        text = text[:end + 1] if end > HISTORY_THINK_CHARS // 2 else text
    return text


async def ask_stream_guarded(http, url, body) -> tuple[str, dict]:
    """The model's call, streamed: the thinking is checked as it arrives and the request is closed once a sentence
    repeats REPEAT_TIMES times. Cut short, the reply has no JSON and decide() asks for the action another way.
    usage: prompt_tokens (from the last chunk, when the call ran to the end), reasoning, repeat_cut."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    reasoning, content, usage, cut = [], [], {}, False
    checked = 0
    for attempt in range(5):
        reasoning, content, usage, cut, checked = [], [], {}, False, 0
        try:
            async with http.stream("POST", url, json=body) as r:
                if r.status_code >= 500 or r.status_code == 429:
                    await asyncio.sleep(10 * (attempt + 1))
                    continue
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        ch = json.loads(data)
                    except ValueError:
                        continue
                    if ch.get("usage"):
                        usage = dict(ch["usage"])
                    for c in ch.get("choices") or []:
                        dl = c.get("delta") or {}
                        if dl.get("reasoning_content"):
                            reasoning.append(dl["reasoning_content"])
                        if dl.get("content"):
                            content.append(dl["content"])
                    if reasoning and not content:                # thinking sent apart (llama-server)
                        whole = "".join(reasoning)
                    elif content and not reasoning:              # thinking inside the reply, until </think>
                        whole = "".join(content)
                        whole = "" if "</think>" in whole else whole.replace("<think>", "")
                    else:
                        whole = ""
                    if whole and len(whole) - checked > 300:
                        checked = len(whole)
                        if (at := first_repeat(whole)) > 0:      # going round: stop the model here
                            reasoning, content, cut = [whole[:at]], [], True
                            break
            break
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == 4:
                raise
            await asyncio.sleep(10 * (attempt + 1))
    text = "".join(content)
    usage["reasoning"] = "".join(reasoning)
    usage["repeat_cut"] = cut
    if cut:
        usage.pop("prompt_tokens", None)
        return "", usage
    return text, usage


async def ask(http, server, extra, user_text, shot_b64, turns, max_tokens, think=None, prefill=None) -> tuple[str, dict]:
    """(reply text, usage). usage also carries "reasoning": the model's thinking. think: the thinking switch for this
    call (default THINK). prefill: the start of the reply, which the model continues."""
    url = server + "/v1/chat/completions"
    body = {"model": "snowy", "temperature": 0, "max_tokens": max_tokens, "messages": [
        {"role": "system", "content": SYSTEM}, *turns,
        {"role": "user", "content": [{"type": "text", "text": user_text},
                                     {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{shot_b64}"}}]}],
        # earlier thinking is shown to the model only with preserve_thinking (without it the history is actions alone)
        "chat_template_kwargs": {"enable_thinking": THINK if think is None else think, "preserve_thinking": True}}
    if prefill is not None:
        body["messages"].append({"role": "assistant", "content": prefill})
        body["continue_final_message"], body["add_generation_prompt"] = True, False
    for k, v in extra.items():             # SNOWY_EXTRA_BODY: fields in a JSON object are merged, anything else replaces
        body[k] = {**body[k], **v} if isinstance(v, dict) and isinstance(body.get(k), dict) else v
    if think is not None:
        body["chat_template_kwargs"]["enable_thinking"] = think
    if prefill is None and body["chat_template_kwargs"].get("enable_thinking"):
        return await ask_stream_guarded(http, url, body)
    for attempt in range(5):
        try:
            r = await http.post(url, json=body)
        except (httpx.TimeoutException, httpx.TransportError):   # a stuck call is tried again, not a failed run
            if attempt == 4:
                raise
            await asyncio.sleep(10 * (attempt + 1))
            continue
        if r.status_code < 500 and r.status_code != 429:
            break
        await asyncio.sleep(10 * (attempt + 1))
    r.raise_for_status()
    d = r.json()
    msg, usage = d["choices"][0]["message"], dict(d.get("usage") or {})
    usage["reasoning"] = msg.get("reasoning") or msg.get("reasoning_content") or ""
    return msg.get("content") or "", usage


async def decide(http, server, extra, turns, user, b64) -> tuple[dict, dict]:
    """One step's action from the model. Thinking and reply share the token limit; when the thinking runs past
    THINK_CAP (or was cut for going round) there is no action in the reply. Then the thinking so far is closed and
    the model writes the action after it; if that gives none either, the step is asked once more without thinking."""
    text, u = await ask(http, server, extra, user, b64, turns, max_tokens=THINK_CAP + 800)
    if "</think>" in text:
        u["reasoning"], text = text.split("</think>")[0].replace("<think>", "").strip(), text.split("</think>")[-1]
    if parse(text).get("action") in (None, "invalid"):   # past the thinking cap
        partial = (u.get("reasoning") or "").strip()
        cut = max(partial.rfind(". "), partial.rfind(".\n"))
        partial = partial[:cut + 1] if cut > 0 else partial
        t2 = None
        if partial:
            try:
                t2, u2 = await ask(http, server, extra, user, b64, turns, max_tokens=2500,
                                   prefill=f"<think>\n{partial}\n</think>\n\n")
            except httpx.HTTPStatusError:                # a server that takes no started reply: the next way
                t2 = None
            if t2 is not None and parse(t2).get("action") in (None, "invalid"):
                t2 = None
            elif t2 is not None:
                u2["reasoning"] = partial
        if t2 is None:
            t2, u2 = await ask(http, server, extra, user, b64, turns, max_tokens=2500, think=False)
        text, u = t2, u2
    return normalise(parse(text)), u


# ---------------------------------------------------------------- stops, pauses and questions

def check_stop(expected: tuple | None) -> str:
    """'' to go on, or why to stop. The corner and the stop file stop; the user moving the mouse pauses."""
    if STOP_FILE.exists():
        return "the stop file ~/.snowy/stop exists"
    if locked():
        return "the Mac is locked (Snowy never acts on the lock screen)"
    x, y = mouse_at()
    if x <= 2 and y <= 2:
        return "the mouse was moved into the top-left corner"
    if expected and abs(x - expected[0]) + abs(y - expected[1]) > 12:
        return MOVED
    return ""


async def wait_mouse_rest(rest: float = 4, limit: float = 600) -> str:
    """The user has taken the mouse (to do something themselves, to sign in): Snowy waits until the mouse has been
    still for `rest` seconds, then goes on from a fresh screenshot. '' to go on, or why to stop."""
    print("     paused: you have the mouse. Snowy goes on when it has been still for a few seconds.", flush=True)
    overlay(state="paused", caption="Paused: you have the mouse. I'll go on when it has been still for a few seconds.")
    t0, last, still = time.monotonic(), mouse_at(), time.monotonic()
    while time.monotonic() - t0 < limit:
        await asyncio.sleep(0.5)
        if STOP_FILE.exists():
            return "the stop file ~/.snowy/stop exists"
        if locked():
            return "the Mac is locked (Snowy never acts on the lock screen)"
        now = mouse_at()
        if now[0] <= 2 and now[1] <= 2:
            return "the mouse was moved into the top-left corner"
        if abs(now[0] - last[0]) + abs(now[1] - last[1]) > 3:
            last, still = now, time.monotonic()
        elif time.monotonic() - still >= rest:
            overlay(state="on", caption="")
            return ""
    return "the user kept the mouse for 10 minutes"


async def watched(job) -> tuple:
    """Waits for the model's reply, and ends the wait at once when the user stops the run (the corner, the stop
    file) or the Mac locks. (the reply or None, why it was stopped or '')."""
    job = asyncio.ensure_future(job)
    try:
        while not job.done():
            await asyncio.wait({job}, timeout=0.25)
            if not job.done() and (why := check_stop(None)):
                return None, why
        return job.result(), ""
    finally:
        job.cancel()


def back_to(app: str):
    """Answering in the terminal brings the terminal to the front. This puts the app Snowy was working in back in
    front, so that the click or key that follows reaches that app and not the terminal."""
    try:
        if app and front_app() != app:
            subprocess.run(["open", "-a", app], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            t0 = time.monotonic()
            while front_app() != app and time.monotonic() - t0 < 3:
                time.sleep(0.1)
    except Exception:
        pass


TERM = None        # the terminal this was started from: hidden while Snowy works, so its own log is not on screen


def hide_terminal(first: bool = False):
    """Snowy's own terminal would be the first thing the model sees, with Snowy's log in it. Hide it while Snowy
    works; it comes back for a question and at the end."""
    global TERM
    try:
        if first:
            import AppKit
            app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            if app is not None and str(app.localizedName()) in TERMINAL_APPS:
                TERM = app
        if TERM is not None:
            TERM.hide()
            time.sleep(0.6)
    except Exception:
        pass


def show_terminal():
    try:
        if TERM is not None:
            TERM.unhide()
            TERM.activateWithOptions_(1 << 1)          # in front, whatever app is active
            time.sleep(0.4)
    except Exception:
        pass


def confirm(question: str) -> bool:
    """A risky click or key needs a yes in the terminal. With no terminal to ask in, the answer is no."""
    if not sys.stdin.isatty():
        return False
    app = front_app()
    show_terminal()
    overlay(caption="Waiting for your yes or no in the terminal.")
    print(f"\n>>> CONFIRM: Snowy wants to {question}. This may send, delete, buy or change something.\n"
          ">>> Allow? [y/N] ", end="", flush=True)
    yes = sys.stdin.readline().strip().lower() in ("y", "yes")
    hide_terminal()
    back_to(app)
    return yes


def user_says(question: str) -> str:
    if not sys.stdin.isatty():
        return NO_USER_REPLY
    app = front_app()
    show_terminal()
    overlay(caption="Snowy has a question for you in the terminal.")
    print(f"\n>>> SNOWY ASKS: {question}\n>>> Your reply (Enter for none): ", end="", flush=True)
    reply = sys.stdin.readline().strip() or NO_USER_REPLY
    hide_terminal()
    back_to(app)
    return reply


# ---------------------------------------------------------------- one action

async def act(a: dict, zoom: tuple | None) -> tuple[str, tuple | None]:
    """Carries out one action. Returns (what happened, the next zoom box or None)."""
    kind, mask = a.get("action"), mods_mask(a.get("mods"))
    if str(kind).startswith("memory_"):
        return memory_act(a), None
    target = str(a.get("target") or "")
    if kind in ("click", "drag") and risky(target) and a.get("button") != "right":
        if not confirm(f"{kind} {target}"):
            return "not done: the user did not allow it", None
    if kind in ("type", "key"):
        app = front_app()
        if app in DENY_TYPING_APPS:
            return f"not done: {app} is the front app, and typing or keys are not allowed there", None
        if app in TERMINAL_APPS:
            what = f'type "{str(a.get("text", ""))[:200]}"' if kind == "type" else f'press {a.get("key", "")}'
            if not confirm(f"{what} in {app}, where it can run as a command"):
                return f"not done: {app} is a terminal, and the user did not allow typing or keys there", None
        if kind == "type" and focus_is_password():
            return "not done: the focus is a password field; passwords are typed by the user (ask them)", None
    if kind in ("tool", "run", "read_file"):
        return f"not done: there is no {kind} action", None
    if kind == "click":
        x, y = to_points(a, zoom)
        click(x, y, str(a.get("button") or "left").lower(), max(1, min(int(a.get("count") or 1), 3)), mask)
        return "", None
    if kind == "hover":
        x, y = to_points(a, zoom)
        move(x, y)          # one jump, as for clicks: a glide can close an open submenu on the way
        return "", None
    if kind == "drag":
        if "x2" not in a or "y2" not in a:
            return "not done: a drag needs x2, y2 (where to release)", None
        x0, y0 = to_points(a, zoom)
        x1, y1 = to_points(a, zoom, "x2", "y2")
        drag(x0, y0, x1, y1, mask)
        return "", None
    if kind == "scroll":
        sw, sh = screen_points()
        _, _, zw, zh = zoom or (0, 0, sw, sh)
        d = str(a.get("direction") or "down").lower()
        side = d in ("left", "right")
        by = a.get("by")
        if isinstance(by, str):
            try:
                by = float(by)
            except ValueError:
                by = None
        dist = ((float(by) * (zw if side else zh)) if 0 < by <= 1 else      # a fraction of the area
                (float(by) * (zw if side else zh) / 1000)) \
            if isinstance(by, (int, float)) and by > 0 else (zw / 3 if side else zh * 0.6)
        x, y = to_points(a, zoom) if "x" in a else mouse_at()
        if "x" not in a and not side:               # no place named: wherever the pointer was left, which may be a map
            return scroll_checked(x, y, dist if d == "down" else -dist, mask), None
        scroll(x, y, dist if d == "right" else -dist if d == "left" else 0,
               dist if d == "down" else -dist if d == "up" else 0, mask)
        return "", None
    if kind == "type":
        text = str(a.get("text") or "")
        if not text:
            return "not done: no text given", None
        type_text(text)
        return "", None
    if kind == "key":
        spec = str(a.get("keys") or "")
        try:
            code, kmask, norm = parse_keys(spec)
        except ValueError as e:
            return f"not done: {e}", None
        if norm in RISKY_KEYS or norm in CHANGE_KEYS:
            if not confirm(f"press {norm}"):
                return "not done: the user did not allow it", None
            if front_app() != app:                  # the yes was typed in the terminal and the app did not come back
                return f"not done: {app} was no longer the front app when the user allowed it", None   # in front
        press(code, kmask)
        return "", None
    if kind == "gesture":
        g = GESTURES.get(str(a.get("name") or ""))
        if not g:
            return f"not done: no gesture named {a.get('name')!r}", None
        how, what = g
        if how == "run":
            subprocess.Popen(what, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            code, kmask, _ = parse_keys(what)
            press(code, kmask)
        await asyncio.sleep(0.6)
        return "", None
    if kind == "zoom":
        x, y = to_points(a, zoom)
        return "", zoom_box(x, y)
    if kind == "wait":
        s = a.get("seconds")
        await asyncio.sleep(min(float(s), 30) if isinstance(s, (int, float)) and s > 0 else 2)
        return "", None
    return f"not done: {kind!r} is not an action here", None


# ---------------------------------------------------------------- one task

def short(text: str, n: int = 400) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


async def run(task: str, max_steps: int, max_seconds: float, server: str) -> str:
    extra = json.loads(os.environ.get("SNOWY_EXTRA_BODY", "{}"))       # extra fields for the request, for testing
    STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
    STOP_FILE.unlink(missing_ok=True)
    print("\nSnowy is about to use your mouse and keyboard. Moving the mouse pauses it; the top-left corner of the "
          "screen stops it, and so does Ctrl+C here.\nThis window hides while Snowy works and comes back when it is done or has "
          "a question.\n", flush=True)
    await asyncio.sleep(4)
    hide_terminal(first=True)
    if os.environ.get("SNOWY_OVERLAY", "1") != "0":
        overlay_start()                  # glowing screen edge + the current thought (never in the screenshots)
    turns, last_result, zoom, answer, stop, done = [], "", None, None, "", False
    expected, pairs, step, t0 = None, [], 1, time.monotonic()
    async with httpx.AsyncClient(timeout=600) as http:
        while step <= max_steps:
            why = check_stop(expected)
            if why == MOVED:
                why = await wait_mouse_rest()
            if not why and max_seconds and time.monotonic() - t0 > max_seconds:
                why = "the time limit was reached"
            if why:
                stop = why
                break
            full = capture()
            seen_at = mouse_at()
            img = view(full, zoom)
            b64 = jpeg_b64(img)
            app, win_before = front_app(), windows_sig()
            budget = f"\nSTEP {step} OF {max_steps}." + (" This is the last step." if step == max_steps else "")
            user = ((f"TASK: {task}" if not turns else f"RESULT OF YOUR LAST ACTION: {last_result}")
                    + f"\nFRONT APP: {app or 'none'}{budget}")
            if zoom:
                user += ("\nTHIS SCREENSHOT IS ZOOMED: it shows part of the screen enlarged 2x"
                         "; x, y refer to this zoomed view. The zoom ends after this action.")
            user += f"\nMEMORY:\n{memory_text()}" + "\nWhat is the next action?"
            t_step = time.monotonic()
            got, why = await watched(decide(http, server, extra, turns, user, b64))
            if why:
                stop = why
                break
            a, u = got
            kind = a.get("action")
            thought = trim_thought((u.get("reasoning") or "").strip())
            overlay(caption=thought or str(a.get("thought") or a.get("target") or ""))
            if step == max_steps and kind not in ("answer", "blocked"):
                a = {"action": "blocked", "text": "Ran out of steps."}
                kind = "blocked"
            seconds = time.monotonic() - t_step
            if kind in ("click", "hover", "drag", "scroll", "type", "key", "gesture") and (why := check_stop(seen_at)):
                # stopped, or the user took the mouse while Snowy was deciding: it does not act on a screen the
                # user may have changed. Once the mouse rests, the same step is asked again on a fresh screenshot.
                if why == MOVED:
                    why = await wait_mouse_rest()
                if why:
                    stop = why
                    break
                expected = None
                continue
            result, next_zoom = "", None
            if kind == "ask":
                result = f'the user replied: "{user_says(str(a.get("text", "")))}"'
            elif kind == "invalid":
                result = "not done: the reply had no readable action"
            elif kind not in ("answer", "blocked"):
                try:
                    result, next_zoom = await act(a, zoom)
                except Exception as e:                       # one failed action is reported, not a crashed run
                    result = f"not done: {type(e).__name__}: {e}"
            print(f"{step:>3}  {said(a)}" + (f" -> {result}" if result else "") + f"  ({seconds:.1f} s)"
                  + (f"\n     {short(thought)}" if thought else ""), flush=True)
            if kind in ("answer", "blocked"):
                answer, done = str(a.get("text", "")), kind == "answer"
                print("\n" + ("ANSWER: " if done else "STOPPED: ") + answer, flush=True)
                break
            # the loop stop: the same action on the same screen 5 times, or a short cycle of actions 3-4 times
            sig = json.dumps({k: (round(v / 25) if k in ("x", "y") and isinstance(v, (int, float)) else v)
                              for k, v in sorted(a.items()) if k not in ("raw",)})
            pairs.append(((screen_small(img), win_before, kind), sig))
            if (looped := loop_found(pairs)):
                stop = f"Snowy was going round in circles ({looped})"
                break
            last_result = said(a) + (f" -> {result}" if result else "")
            kept = thought                                   # earlier steps stay as turns: the thinking and the action
            if kept and turns and turns[-1].get("reasoning_content", "").strip() == kept:
                kept = ""
            turns += [{"role": "user", "content": user},
                      {"role": "assistant", "content": json.dumps({k: v for k, v in a.items() if k not in ("raw",)}),
                       "reasoning_content": kept}]
            while (u.get("prompt_tokens") or 0) > HISTORY_TOKENS and len(turns) > 6:
                del turns[2:4]                              # oldest steps go first; the task turn stays
                u["prompt_tokens"] = int(u["prompt_tokens"] * (len(turns) - 2) / len(turns))
            zoom = next_zoom
            await asyncio.sleep(0.8 if kind in ("click", "key", "gesture", "type") else 0.3)   # let the screen settle
            expected = mouse_at()
            step += 1
    overlay(state="off")
    if stop:
        print(f"\nSTOPPED: {stop}.", flush=True)
    if MEMORY and not done:                      # no final answer: what it wrote down is the result
        print("Notes it saved along the way:\n" + "\n".join(f"- {t}" for _, t in sorted(MEMORY.items())), flush=True)
    return answer or ""


# ---------------------------------------------------------------- the glowing screen edge (its own process)

OVERLAY = None      # the child process: a glowing screen edge while Snowy has the screen, and its current thought as
                    # a caption. For the person watching; its windows are left out of screenshots.


def overlay_start():
    """Starts the overlay. It ends by itself when this process does, because it reads our pipe. Never raises: a run
    is the same without it."""
    global OVERLAY
    try:
        OVERLAY = subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), OVERLAY_ARG],
                                   stdin=subprocess.PIPE, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        OVERLAY = None
    overlay(state="on")


def overlay(**msg):
    """{"state": "on" | "paused" | "off"} and/or {"caption": text}; does nothing when the overlay is not running."""
    if OVERLAY is not None and OVERLAY.poll() is None:
        try:
            OVERLAY.stdin.write(json.dumps(msg) + "\n")
            OVERLAY.stdin.flush()
        except (OSError, ValueError):
            pass


GLOW = 34                    # how far the glow reaches in from the edge, points
FADE = [0.95, 0.62, 0.36, 0.19, 0.09, 0.03, 0.0]      # its strength from the edge inward
TURN_S = 7.0                 # one trip of the colours round the screen
CAPTION_W = 0.64             # caption width as a share of the screen
CAPTION_MAX_CHARS = 520
WARM = ["#FFB300", "#FF7A1A", "#FF4D6D", "#FFD166", "#FF9E00", "#FFB300"]        # Hoot amber, round to itself
GREY = ["#B8B8B8", "#8E8E8E", "#D0D0D0", "#9A9A9A", "#B8B8B8", "#B8B8B8"]


def rgb(h, a=1.0):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return Quartz.CGColorCreateGenericRGB(r, g, b, a)


def panel(rect):
    """A see-through window above everything that never takes focus, lets every click through and is left out of
    screen captures (so the model never sees its own glow or thoughts)."""
    w = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        rect, AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
        AppKit.NSBackingStoreBuffered, False)
    w.setOpaque_(False)
    w.setBackgroundColor_(AppKit.NSColor.clearColor())
    w.setIgnoresMouseEvents_(True)
    w.setHasShadow_(False)
    w.setSharingType_(AppKit.NSWindowSharingNone)           # not in screenshots: the model must never see this
    w.setLevel_(AppKit.NSScreenSaverWindowLevel)            # above menus, the Dock and full-screen apps
    w.setCollectionBehavior_(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                             | AppKit.NSWindowCollectionBehaviorStationary
                             | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                             | AppKit.NSWindowCollectionBehaviorIgnoresCycle)
    w.contentView().setWantsLayer_(True)
    return w


class Overlay:
    def __init__(self):
        scr = AppKit.NSScreen.screens()[0]                  # the main display: the one Snowy uses
        self.frame = f = scr.frame()
        self.visible = scr.visibleFrame()
        W, H = f.size.width, f.size.height
        self.edge = panel(f)
        root = self.edge.contentView().layer()
        self.holder = Quartz.CALayer.layer()
        self.holder.setFrame_(Quartz.CGRectMake(0, 0, W, H))
        self.holder.setOpacity_(0.0)
        root.addSublayer_(self.holder)
        side = math.hypot(W, H) + 40                        # a square that covers the screen at any angle
        self.grad = Quartz.CAGradientLayer.layer()
        self.grad.setType_(Quartz.kCAGradientLayerConic)
        self.grad.setFrame_(Quartz.CGRectMake((W - side) / 2, (H - side) / 2, side, side))
        self.grad.setStartPoint_(Quartz.CGPointMake(0.5, 0.5))
        self.grad.setEndPoint_(Quartz.CGPointMake(0.5, 0.0))
        self.grad.setColors_([rgb(c) for c in WARM])
        self.holder.addSublayer_(self.grad)
        mask = Quartz.CALayer.layer()                       # four edge bands, bright at the edge, fading inward
        mask.setFrame_(self.holder.bounds())
        fade = [Quartz.CGColorCreateGenericRGB(1, 1, 1, a) for a in FADE]
        stops = [i / (len(FADE) - 1) for i in range(len(FADE))]
        for rect, start, end in ((Quartz.CGRectMake(0, 0, GLOW, H), (0, 0.5), (1, 0.5)),            # left
                                 (Quartz.CGRectMake(W - GLOW, 0, GLOW, H), (1, 0.5), (0, 0.5)),     # right
                                 (Quartz.CGRectMake(0, 0, W, GLOW), (0.5, 0), (0.5, 1)),            # bottom
                                 (Quartz.CGRectMake(0, H - GLOW, W, GLOW), (0.5, 1), (0.5, 0))):    # top
            g = Quartz.CAGradientLayer.layer()
            g.setFrame_(rect)
            g.setColors_(fade)
            g.setLocations_(stops)
            g.setStartPoint_(Quartz.CGPointMake(*start))
            g.setEndPoint_(Quartz.CGPointMake(*end))
            mask.addSublayer_(g)
        self.holder.setMask_(mask)
        spin = Quartz.CABasicAnimation.animationWithKeyPath_("transform.rotation.z")
        spin.setFromValue_(0.0)
        spin.setToValue_(-2 * math.pi)
        spin.setDuration_(TURN_S)
        spin.setRepeatCount_(float("inf"))
        self.grad.addAnimation_forKey_(spin, "spin")
        self.state = "off"

        cw = round(W * CAPTION_W)
        self.cap = panel(AppKit.NSMakeRect(f.origin.x + (W - cw) / 2, self.visible.origin.y + 18, cw, 60))
        bg = self.cap.contentView().layer()
        bg.setCornerRadius_(16)
        bg.setBackgroundColor_(Quartz.CGColorCreateGenericRGB(0.06, 0.06, 0.07, 0.82))
        bg.setBorderWidth_(1)
        bg.setBorderColor_(rgb("#FFB300", 0.35))
        self.text = AppKit.NSTextField.wrappingLabelWithString_("")
        self.text.setTextColor_(AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.97, 1.0))
        self.text.setFont_(AppKit.NSFont.systemFontOfSize_weight_(15, AppKit.NSFontWeightMedium))
        self.text.setAlignment_(AppKit.NSTextAlignmentCenter)
        self.text.setMaximumNumberOfLines_(4)
        self.text.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self.text.cell().setWraps_(True)
        self.text.cell().setTruncatesLastVisibleLine_(True)
        self.text.setSelectable_(False)
        self.cap.contentView().addSubview_(self.text)
        self.cw = cw

    def set_state(self, state):
        if state == self.state:
            return
        self.state = state
        Quartz.CATransaction.begin()
        Quartz.CATransaction.setAnimationDuration_(0.6)
        if state == "off":
            self.holder.setOpacity_(0.0)
            self.cap.orderOut_(None)
            AppHelper.callLater(0.7, lambda: self.state == "off" and self.edge.orderOut_(None))
        else:
            self.edge.orderFrontRegardless()
            self.grad.setColors_([rgb(c) for c in (GREY if state == "paused" else WARM)])
            self.holder.setOpacity_(0.55 if state == "paused" else 1.0)
        Quartz.CATransaction.commit()

    def set_caption(self, text):
        text = " ".join(str(text or "").split())
        if not text or self.state == "off":
            self.cap.orderOut_(None)
            return
        if len(text) > CAPTION_MAX_CHARS:
            text = text[:CAPTION_MAX_CHARS].rsplit(" ", 1)[0] + "…"
        self.text.setStringValue_(text)
        pad_x, pad_y = 22, 13
        inner = self.cw - 2 * pad_x
        self.text.setPreferredMaxLayoutWidth_(inner)
        attr = AppKit.NSAttributedString.alloc().initWithString_attributes_(text, {AppKit.NSFontAttributeName: self.text.font()})
        need = attr.boundingRectWithSize_options_(AppKit.NSMakeSize(inner - 4, 1000), AppKit.NSStringDrawingUsesLineFragmentOrigin)
        line = AppKit.NSLayoutManager.alloc().init().defaultLineHeightForFont_(self.text.font())
        th = math.ceil(min(need.size.height, 4 * line) + 2)
        h = th + 2 * pad_y
        self.cap.setFrame_display_(AppKit.NSMakeRect(self.frame.origin.x + (self.frame.size.width - self.cw) / 2,
                                                     self.visible.origin.y + 18, self.cw, h), True)
        self.text.setFrame_(AppKit.NSMakeRect(pad_x, pad_y, inner, th))
        self.cap.orderFrontRegardless()

    def handle(self, msg):
        if "state" in msg:
            self.set_state(msg["state"] if msg["state"] in ("on", "paused", "off") else "on")
        if "caption" in msg:
            self.set_caption(msg["caption"])


def overlay_main():
    """The overlay process: reads one JSON object a line on stdin ({"state": ...} and/or {"caption": ...}) and quits
    when stdin closes, so it can never outlive the run that started it."""
    global AppKit, AppHelper
    import AppKit
    from PyObjCTools import AppHelper
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)      # no Dock icon, never frontmost
    ov = Overlay()

    def read():
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                AppHelper.callAfter(ov.handle, msg)
        AppHelper.callAfter(AppHelper.stopEventLoop)

    threading.Thread(target=read, daemon=True).start()
    AppHelper.runEventLoop(installInterrupt=True)


# ---------------------------------------------------------------- the model server

def server_up(url: str) -> bool:
    try:
        return httpx.get(url + "/health", timeout=2).status_code == 200
    except Exception:
        return False


def start_server(model: str, mmproj: str, port: int):
    """Start llama-server with Snowy and wait until it answers. Returns the process."""
    exe = shutil.which("llama-server")
    if not exe:
        sys.exit("llama.cpp is not installed. Install it with:  brew install llama.cpp")
    log = Path.home() / ".cache" / "snowy" / "server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    src = ["-m", model] + (["--mmproj", mmproj] if mmproj else []) if model.endswith(".gguf") else ["-hf", model]
    cmd = [exe, *src, "-c", "65536", "-np", "1", "--jinja", "-ngl", "999", "--port", str(port), "--host", "127.0.0.1"]
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    print("Starting Snowy on this computer. The first run downloads the model (about 22 GB).", flush=True)
    t0, url = time.time(), f"http://127.0.0.1:{port}"
    while not server_up(url):
        if proc.poll() is not None:
            tail = "".join(open(log, errors="replace").readlines()[-12:])
            sys.exit(f"The model server stopped while starting. Its last lines ({log}):\n{tail}")
        time.sleep(2)
        if int(time.time() - t0) % 30 < 2:
            print(f"  still loading ({int(time.time() - t0)} s) ...", flush=True)
    print(f"Snowy is ready ({int(time.time() - t0)} s).", flush=True)
    return proc


def check_ready():
    """Snowy can see the screen and use the mouse and keyboard only with two macOS permissions, given to the app
    this script runs in (the terminal). Without them, say where to switch them on and stop."""
    sees, acts = Quartz.CGPreflightScreenCaptureAccess(), AS.AXIsProcessTrusted()
    if not (sees and acts):
        Quartz.CGRequestScreenCaptureAccess()            # macOS shows its own prompts and lists the app
        AS.AXIsProcessTrustedWithOptions({AS.kAXTrustedCheckOptionPrompt: True})
        term = os.environ.get("TERM_PROGRAM", "")
        term = {"Apple_Terminal": "Terminal", "iTerm.app": "iTerm", "vscode": "Visual Studio Code",
                "WarpTerminal": "Warp", "ghostty": "Ghostty"}.get(term, term) or "your terminal app"
        sys.exit(f"Snowy needs two permissions for {term} (the app you ran this from):\n"
                 f"  Screen Recording: {'ok' if sees else 'MISSING'}\n"
                 f"  Accessibility:    {'ok' if acts else 'MISSING'}\n"
                 f"Open System Settings > Privacy & Security, switch both on for {term}, then quit {term}, open it "
                 "again and run the same command.")
    if locked():
        sys.exit("The Mac is locked: unlock it first (Snowy never acts on the lock screen).")


def main():
    if sys.argv[1:] == [OVERLAY_ARG]:
        return overlay_main()
    ap = argparse.ArgumentParser(prog="snowy", description="Give Snowy a task in plain words; it does it on this Mac with the mouse "
                                             "and keyboard. Stop it: mouse to the top-left corner, or Ctrl+C.")
    ap.add_argument("task", nargs="*", help='the task, e.g. "Open TextEdit and write a haiku about owls"')
    ap.add_argument("--steps", type=int, default=40, help="the most steps Snowy may take (default 40)")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes (default: no limit)")
    ap.add_argument("--model", default=REPO, help="a Hugging Face repository, or the path of a .gguf file")
    ap.add_argument("--mmproj", default="", help="with a .gguf path: the path of the vision file")
    ap.add_argument("--server", default="", help="use a llama-server that is already running, e.g. http://127.0.0.1:8089")
    a = ap.parse_args()
    task = " ".join(a.task).strip() or input("What should Snowy do?\n> ").strip()
    if not task:
        sys.exit("No task given.")
    check_ready()
    server, proc = a.server.rstrip("/").removesuffix("/v1"), None
    if not server:
        server = f"http://127.0.0.1:{PORT}"
        if not server_up(server):
            proc = start_server(a.model, a.mmproj, PORT)
        else:
            print(f"Using the model server that is already running on port {PORT}.", flush=True)
    try:
        asyncio.run(run(task, a.steps, a.minutes * 60, server))
    except KeyboardInterrupt:
        print("\nStopped.")
    except httpx.HTTPError as e:
        print(f"\nSTOPPED: the model server did not answer ({type(e).__name__}: {e}).")
    finally:
        overlay(state="off")
        show_terminal()
        if proc:                                                       # only a server this script started
            proc.terminate()


if __name__ == "__main__":
    main()
