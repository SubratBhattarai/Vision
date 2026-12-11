# VISION — Biometric Proximity Lock & Workspace Privacy Defender

VISION sits silently in your Windows system tray and watches your webcam. It:

- **Locks your PC when you walk away, and unlocks it when you come back**: your enrolled face disappears, a 5 s countdown runs, media pauses at 2 s, then a full-screen curtain covers the screen and blocks the keyboard. Your face lifts it instantly with **no password**. Anyone touching the keyboard or mouse, an unknown face, or a 2-minute absence switches to the real Windows lock.
- **Hides sensitive windows from shoulder surfers**: if someone else's face shows up next to yours, dark "privacy shields" cover any window whose title matches your keywords (Terminal, Code, Bank, Private…), and they lift 1.5 s after the other person leaves.
- **Runs 100% locally and costs nothing**: open-source libraries only, no cloud calls, no API keys. Face data never leaves `./data/`.

> Windows 10/11 only. Python **3.12 or 3.11, 64-bit** (other versions are not supported).

---

## Contents

1. [Quick start](#1-quick-start)
2. [Controls (tray and hotkeys)](#2-controls)
3. [How it works (state machine)](#3-how-it-works)
4. [Project structure](#4-project-structure)
5. [Configuration reference](#5-configuration-reference)
6. [GPU acceleration (CUDA / DirectML / CPU fallback)](#6-gpu-acceleration)
7. [Fail-safes: why you can't get locked out](#7-fail-safes)
8. [Run at Windows startup](#8-run-at-windows-startup)
9. [Troubleshooting](#9-troubleshooting)
10. [Security notes and limitations](#10-security-notes--limitations)

---

## 1. Quick start

### Prerequisites (one time)
1. **Python 3.12 (or 3.11), 64-bit** from <https://www.python.org/downloads/windows/>. During install, tick **"Add python.exe to PATH"**.
2. A webcam.

**No Visual Studio or C++ compiler is needed.** VISION runs InsightFace's `buffalo_sc` models directly on ONNX Runtime instead of using the `insightface` pip package, which has to compile C++ code.

### Install
Double-click **`setup.bat`**. It will:
- create a private virtual environment in `.venv\`
- **always build a fresh `.venv`**, so re-running it repairs any broken install
- install the exact, pre-verified versions in `requirements.txt` (prebuilt wheels only, nothing compiles)
- install the optional extras (`pycaw` audio control, `mediapipe` blink check). If one fails, setup prints a warning and carries on
- clean up conflicting OpenCV packages so exactly one remains: `opencv-contrib-python`
- check every import and print which ONNX execution providers (CPU/GPU) it found
- download the free `buffalo_sc` face models (~15 MB) into `data/models/`

### Enroll your face
Double-click **`enroll.bat`**. Sit where you normally work, with normal lighting.
- After a 3 s countdown it captures **15 samples in about 10 s** across 4 poses: **center → left → right → looking down at the keyboard**.
- The first run downloads the free `buffalo_sc` model (~15 MB) into `data/models/`. This is the only network access VISION ever makes.
- It saves `data/authorized_embedding.npy` and prints a **suggested similarity threshold**. Run `enroll.bat --apply-threshold` to write that value into `config.json` automatically.

### Run
Double-click **`run.bat`**. A **V** icon appears in the tray (click the `^` arrow near the clock if it's hidden).
- 🟢 green = monitoring  🟡 yellow = paused / not enrolled / error  🔴 red = alert, away, or locked

Use **`run_console.bat`** instead if you want to watch the live logs while you tune settings.

---

## 2. Controls

| Action | Hotkey | Tray menu | What happens |
|---|---|---|---|
| **Enable / Disable** | `Ctrl+Alt+S` | Enable/Disable monitoring | When off, the webcam is **fully released** (camera light goes off) and the worker thread sleeps on an event, so it uses 0% CPU/GPU. |
| **Panic lock** | `Ctrl+Alt+Shift+L` | Panic lock now | Minimizes all windows, mutes audio, locks Windows, and puts VISION in `LOCKED` standby until you unlock. |
| **Emergency kill** | `Ctrl+Alt+Shift+K` | Emergency kill | Removes all keyboard hooks, hides every overlay, releases the webcam, and exits. A hard-exit deadline force-quits after 2.5 s if anything hangs. |
| **CLI kill** | `kill.bat` or `python main.py --kill` | — | Asks the running instance to quit, then force-terminates it if it doesn't respond within 4 s. |
| Re-enroll | — | Run face enrollment… | Pauses monitoring, opens the enrollment console, then reloads your identity. |
| Reload config | — | Reload config | Applies `config.json` changes (thresholds, timings, keywords, hotkeys, overlay) without restarting. |

Hotkeys use Windows' native `RegisterHotKey`, so they work whichever window is focused. If another program already uses a combo, VISION falls back to a keyboard hook for it and tells you in the startup notification. Change combos in `config.json` → `hotkeys` (for example `"ctrl+alt+v"`), then tray → Reload config.

> While the away curtain is up, the keyboard is blocked, hotkeys included. Look at the camera, or press any key to go to the Windows lock screen. Ctrl+Alt+Del always works.

---

## 3. How it works

```
             authorized + extra face > 1 s                  extra face gone 1.5 s
   ┌────────────────────────────────────────────►┌───────────────┐
   │                                             │ SHOULDER_SURF │ shields over sensitive windows
┌──┴─────┐◄──────────────────────────────────────┴───────┬───────┘
│ ACTIVE │  2 FPS · cosine similarity · face count       │ you leave
└──┬─────┘                                               ▼
   │ your face missing (2 frames)              ┌──────────────┐
   └──────────────────────────────────────────►│ GRACE_PERIOD │ 10 FPS · HUD countdown
              you come back (media resumes) ◄──┤              │ media paused at 2 s
                                               └──────┬───────┘
                                                      │ 5 s expired
                                                      ▼
                                               ┌──────────────┐
                                               │    LOCKED    │ LockWorkStation · camera released
                                               └──────┬───────┘ waits for WTS_SESSION_UNLOCK
                                                      │ you unlock with your PIN/password
                                                      ▼
                                                   ACTIVE (with a 20 s safety window)
```

- **Recognition**: InsightFace `buffalo_sc` models (SCRFD-500M detector + MobileFaceNet ArcFace recognizer), run directly on ONNX Runtime with insightface's exact letterbox, anchor decoding, NMS and 5-point ArcFace alignment, give a 512-d L2-normalized embedding for each face. Cosine similarity against your enrolled average ≥ `similarity_threshold` means "authorized".
- **Shoulder surfing**: the worker lists open windows with `win32gui.EnumWindows` and keeps those that are visible, not minimized, not on another virtual desktop, and whose title (or process name) matches your keywords. It then sends their `GetWindowRect`/DWM bounds to the GUI thread, which places a click-through shield over each one and shows a HUD pill in the corner. The rects are converted from physical to logical pixels, so mixed-DPI multi-monitor setups line up.
- **Liveness (optional)**: with `enable_liveness_blink_check: true`, the first time your face appears (and again after every absence), VISION runs a short ~15 FPS MediaPipe Face Mesh burst and requires a blink, measured by the Eye Aspect Ratio dropping and recovering. A photo held up to the camera can't blink, so it's treated as unverified.
- **Threads**: Qt GUI (main) · `VisionEngine` worker · `pystray` tray loop · `keyboard` hook thread · `SessionMonitor` (WTS notifications). Background threads never touch widgets. They only emit Qt signals, which run their slots on the GUI thread through queued connections.

---

### Smart lock (face unlock without a password)

No app can unlock the real Windows lock screen. It runs on a protected desktop, and only a signed credential provider or a Windows Hello IR camera can sign you in there. With `"lock_mode": "smart"` (the default), VISION adds its own away-lock in front of it:

| Situation while you're away | Result |
|---|---|
| Your face comes back | Curtain lifts instantly, no password (blink first if `enable_liveness_blink_check` is on) |
| Someone presses a key or moves the mouse | Keys are swallowed. If your face isn't seen within `soft_lock_input_grace_seconds` (1 s), **Windows locks** |
| An unrecognized face looks at the screen for 1.5 s | **Windows locks** |
| You're gone longer than `soft_lock_max_seconds` (120 s) | **Windows locks** |
| VISION crashes or stalls while the curtain is up | A watchdog on the GUI thread **locks Windows** on the next input |

How it protects you:
- The curtain is opaque, always on top, covers every monitor, and absorbs mouse clicks.
- A native low-level keyboard hook blocks typing into your apps.
- The real Windows lock is always the fallback, so a stranger never gets in without your password.

Set `"lock_mode": "windows"` to skip the curtain and lock immediately when the countdown ends.

> **Security note:** the curtain is a strong privacy screen but not a full replacement for the Windows lock. Someone with physical access can still press Ctrl+Alt+Del, and it relies on the webcam check (the blink check helps against photos). For the strictest setup, use `"windows"` mode or lower `soft_lock_max_seconds`.

## 4. Project structure

```
Vision/
├── main.py              Entry point: Qt app, tray, hotkeys, fail-safe, --kill, single-instance guard
├── vision_engine.py     Background state machine (ACTIVE / SHOULDER_SURF / GRACE_PERIOD / LOCKED)
├── overlay.py           PySide6 click-through privacy shields + HUD warning pill
├── enroll.py            15-sample, 4-pose face enrollment (CLI + OpenCV preview)
├── config.json          All thresholds, timings, keywords, hotkeys
├── requirements.txt            exact core versions (verified for Win x64, Python 3.11/3.12)
├── requirements-optional.txt   pycaw + mediapipe extras (never break setup)
├── setup.bat            One-click install into .venv
├── enroll.bat / run.bat / run_console.bat / kill.bat
├── how to run.txt       Short plain-text run guide
├── core/
│   ├── config_loader.py   Paths, defaults, validated config dataclasses
│   ├── face_backend.py    SCRFD + ArcFace on ONNX Runtime (CUDA → DirectML → CPU), model download, matcher
│   ├── liveness.py        MediaPipe EAR blink / micro-movement check
│   ├── camera.py          OpenCV webcam wrapper (fresh frames, clean release)
│   ├── session_monitor.py WTS lock/unlock notifications (desktop-poll fallback)
│   ├── win_utils.py       Safe Windows API wrappers (lock, media keys, mute, windows, processes)
│   ├── tray_icon.py       pystray icon + menu
│   ├── hotkeys.py         Global hotkeys (native RegisterHotKey, keyboard-lib fallback)
│   ├── input_guard.py     Soft-lock keyboard blocker (WH_KEYBOARD_LL) + input detection
│   ├── failsafe.py        Run-once cleanup + hard-exit deadline
│   ├── app_signals.py     Qt signal hubs for cross-thread communication
│   └── logging_setup.py   Rotating log file
└── data/                  (created automatically, stays local)
    ├── authorized_embedding.npy          your averaged face embedding
    ├── authorized_embedding_samples.npy  the individual samples
    ├── enrollment_meta.json              enrollment quality stats
    ├── models/buffalo_sc/                InsightFace models
    └── logs/vision.log                   rotating log (1 MB × 3)
```

---

## 5. Configuration reference

Edit `config.json`, then use tray → **Reload config**. Camera, model and provider changes need a restart. Out-of-range values are clamped to safe limits, and a broken file falls back to the defaults (it never crashes).

| Key | Default | Meaning |
|---|---|---|
| `similarity_threshold` | `0.42` | Cosine similarity needed to count as you. **Lower** = more tolerant (fewer false locks), **higher** = stricter. Typical range is 0.35–0.50 for `buffalo_sc`. |
| `match_mode` | `"mean"` | `"mean"` compares against your averaged embedding. `"best_of_samples"` also accepts a close match to any single sample, which is more tolerant of odd angles. |
| `absence_grace_seconds` | `5.0` | How long you can be gone before it locks. |
| `absence_confirm_frames` | `2` | Consecutive misses needed before grace starts (ignores one-frame glitches). |
| `media_pause_after_seconds` | `2.0` | When during grace to send Play/Pause. |
| `pause_media_on_grace` | `true` | Enable the media pause/resume behavior. |
| `media_pause_requires_audio` | `true` | Only send Play/Pause if audio is actually playing, so the key can't *start* playback. |
| `shoulder_surf_delay_seconds` | `1.0` | An extra face must be visible this long before shields appear. |
| `shield_hide_delay_seconds` | `1.5` | Shields lift this long after the extra face leaves. |
| `shield_during_grace` | `true` | Also shield windows if a stranger is in view while you're away. |
| `sensitive_window_keywords` | list | Case-insensitive substrings of window titles to shield. |
| `sensitive_process_names` | list | Executable names to always shield (e.g. `WindowsTerminal.exe`). |
| `enable_liveness_blink_check` | `false` | Require a blink to accept your face (anti-photo spoofing). |
| `liveness.window_seconds` | `4.0` | How long to wait for a blink. |
| `liveness.ear_closed_ratio` | `0.72` | Eye counts as "closed" below this fraction of your open-eye EAR. |
| `liveness.accept_micro_movement` | `false` | Also accept non-rigid facial micro-movement as proof of life. |
| `liveness.recheck_interval_seconds` | `0` | Re-verify periodically even while present (0 = only after absences). |
| `active_fps` / `alert_fps` / `grace_fps` | `2 / 5 / 10` | Poll rates while normal / extra face suspected / you're away. |
| `camera_index` | `0` | Which webcam to use. Try `1` for an external camera. |
| `camera_backend` | `"dshow"` | `dshow` (fast open/close), `msmf`, or `any`. |
| `min_face_size_px` | `48` | Smaller faces (far in the background) are ignored. |
| `min_detection_score` | `0.55` | Face detector confidence cutoff. |
| `execution_provider` | `"auto"` | `auto`, `cuda`, `directml`, or `cpu`. |
| `arming_delay_seconds` | `3.0` | No auto-lock right after you enable monitoring. |
| `post_unlock_cooldown_seconds` | `20.0` | After you unlock, VISION won't re-lock for this long unless it has recognized you. |
| `max_auto_locks_without_recognition` | `3` | After this many locks in a row without recognizing you, monitoring auto-pauses (prevents lock loops). `0` disables this. |
| `lock_mode` | `"smart"` | `smart` = face-unlockable curtain that escalates to the Windows lock. `windows` = lock Windows straight away. |
| `soft_lock_max_seconds` | `120` | Longest time the face-unlock curtain stays up before Windows locks (0 = no limit). |
| `soft_lock_stranger_seconds` | `1.5` | How long an unrecognized face may look at the curtain before Windows locks. |
| `soft_lock_input_grace_seconds` | `1.0` | After a key or mouse input, how long VISION waits to see your face before locking Windows. |
| `locked_camera_mode` | `"release"` | `release` turns the camera off while locked. `motion` keeps a 1 FPS low-res motion watch and reports motion after you unlock (no images are saved). |
| `start_enabled` | `true` | Start monitoring immediately on launch. |
| `minimize_on_panic` / `mute_on_panic` | `true` | Panic-lock behaviors. |
| `kill_hard_timeout_seconds` | `2.5` | Emergency-kill force-exit deadline. |
| `hotkeys.*` | see file | `keyboard`-library syntax, e.g. `"ctrl+alt+shift+k"`. |
| `overlay.shield_opacity` | `0.95` | Shield darkness (0.6–1.0). |
| `overlay.hud_position` | `"top-right"` | `top-right`, `top-left`, `top-center`, `bottom-right`, `bottom-left`. |
| `overlay.shield_stale_timeout_ms` | `8000` | Dead-man timer: a shield that stops getting updates disappears on its own. |
| `log_level` | `"INFO"` | `DEBUG` logs per-frame similarity scores, which helps when tuning the threshold. |

**Tuning the threshold:** set `"log_level": "DEBUG"` and run `run_console.bat`. Every frame logs `best_sim=…`. Note your typical score at your desk (often 0.55–0.75), then set the threshold about 0.15–0.25 below it.

---

## 6. GPU acceleration

VISION chooses the fastest available ONNX Runtime provider at startup and **falls back automatically**: **CUDA → DirectML → CPU**. If a GPU provider is installed but fails to start (for example, missing cuDNN), it logs a warning and continues on CPU. The tray tooltip and log show which device is in use.

The CPU is perfectly fine: at 2 FPS, `buffalo_sc` uses only a few percent of a modern CPU.

| Option | Commands (inside the venv) | Notes |
|---|---|---|
| **CPU** (default) | nothing | Works everywhere. |
| **NVIDIA CUDA** | `.venv\Scripts\python -m pip uninstall -y onnxruntime`<br>`.venv\Scripts\python -m pip install onnxruntime-gpu==1.32.0` | Needs CUDA 12.x + cuDNN 9 installed and on `PATH`. |
| **DirectML** (any DX12 GPU: NVIDIA/AMD/Intel) | `.venv\Scripts\python -m pip uninstall -y onnxruntime`<br>`.venv\Scripts\python -m pip install onnxruntime-directml==1.24.4` | No CUDA needed. |

Install **only one** onnxruntime package at a time. To force a device, set `"execution_provider"` in `config.json`.

---

## 7. Fail-safes

VISION is designed so that a bug, a camera glitch or a lighting change can never trap you:

- **Locking only uses Windows' own lock screen.** Your normal PIN, password or Windows Hello always unlocks it.
- **Overlays are click-through** (`WindowTransparentForInput` + `WS_EX_TRANSPARENT`) and never take focus. Shields also expire on their own if the worker stops updating them.
- **No camera, no lock.** If the webcam is unplugged or busy, VISION shows an error state and never auto-locks.
- **Post-unlock safety window**: no re-lock for 20 s after you unlock, unless it has actually recognized you.
- **Lock-loop breaker**: after 3 auto-locks in a row without recognizing you, monitoring pauses itself and tells you why.
- **Emergency kill** (`Ctrl+Alt+Shift+K`, tray, `kill.bat`, or `main.py --kill`): graceful cleanup with a hard `os._exit` deadline. Even a forced termination is safe, because Windows automatically frees the webcam, removes the process's keyboard hooks and destroys its windows.
- **Windows API calls are wrapped** in `try/except`, so UAC prompts and secure-desktop switches can't crash the worker.
- **Single instance**: a named mutex stops two copies from fighting over the camera.

---

## 8. Run at Windows startup

1. Press `Win+R`, type `shell:startup`, and press Enter.
2. Right-click → **New → Shortcut**. For the location, enter:
   ```
   "C:\Users\<you>\OneDrive - Loras College\Vision\.venv\Scripts\pythonw.exe" "C:\Users\<you>\OneDrive - Loras College\Vision\main.py"
   ```
3. Open the shortcut's **Properties** and set **Start in** to the Vision folder.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| *"Microsoft Visual C++ 14.0 or greater is required"* (from an older VISION version) | VISION no longer uses the `insightface` package. Run the current `setup.bat` again: it uninstalls the leftovers and needs no compiler. |
| A package fails with *"No matching distribution"* | Setup only accepts 64-bit Python 3.11/3.12, which every pinned version was checked against. If it still happens, make sure `py -3.12 -c "import struct;print(struct.calcsize('P')*8)"` prints 64, then re-run `setup.bat` (it rebuilds `.venv` from scratch). |
| *"Could not delete the old .venv"* | VISION or a terminal is still using it. Run `kill.bat`, close other terminals, and run `setup.bat` again. |
| `cv2.imshow` error / no preview window | Multiple OpenCV packages are installed. Run setup step 6 again, or `enroll.bat --no-preview`. |
| Model download fails (offline or firewall) | Download <https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip> and extract it so that `data\models\buffalo_sc\det_500m.onnx` exists. |
| It locks while I'm sitting there | Re-enroll in your normal lighting. Lower `similarity_threshold` by 0.05, or try `"match_mode": "best_of_samples"`. Use DEBUG logs to see your scores. |
| It doesn't lock when someone else sits down | Raise `similarity_threshold` by 0.03–0.05. |
| Shields appear because of a poster or photo behind me | Raise `min_face_size_px` (e.g. 80) so small background faces are ignored. |
| Shield is misaligned on a second monitor | Report the log line. Shields use DWM bounds and per-monitor DPI conversion. Setting both monitors to the same scaling always works. |
| Camera light stays on when disabled | Check the tray says *Paused*. Some drivers keep the LED on for about a second after release. With `"camera_backend": "msmf"`, try `dshow`. |
| "Camera unavailable" | Close other apps that use the camera (Teams, Zoom, Camera). Check `camera_index`. Windows Settings → Privacy → Camera → allow desktop apps. |
| A hotkey does nothing | Check the startup notification or `vision.log` for `already used by another program`. Pick a different combo in `config.json` → `hotkeys`, then Reload config. |
| Curtain keeps escalating to the Windows lock when I come back | You touched the mouse before the camera saw you. Look at the screen first, raise `soft_lock_input_grace_seconds` (e.g. 2.0), or re-enroll. |
| Media started playing instead of pausing | Keep `media_pause_requires_audio: true` (requires pycaw), or set `pause_media_on_grace: false`. |
| MediaPipe install/import error | It's optional: liveness switches off and everything else works. `setup.bat` installs mediapipe 0.10.21 (Face Mesh API). If you install a newer 1.x by hand, VISION switches to its Tasks FaceLandmarker API automatically, which downloads `face_landmarker.task` (~4 MB) once. |
| GPU not used | See section 6. The log line `ONNX Runtime providers available:` shows what's installed. |
| "VISION is already running" | Use the tray icon, or run `kill.bat` first. |
| Everything is stuck | `Ctrl+Alt+Shift+K`, then `kill.bat`, then Task Manager → end `pythonw.exe`. |

Logs are in `data\logs\vision.log` (tray → Open logs folder).

---

## 10. Security notes & limitations

- VISION is a **convenience and privacy layer**, not a replacement for a strong Windows password or PIN.
- A webcam face check can be fooled by a high-quality **video replay** or 3D mask. The optional blink check stops printed photos and still images only.
- The detector needs adequate lighting. In very dark rooms, recognition drops and VISION treats you as absent. The fail-safes keep that from turning into a lock loop.
- No images are ever saved. Only 512-number embeddings are stored, locally in `data/`. Delete that folder to remove all biometric data.
