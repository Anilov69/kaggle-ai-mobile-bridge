# Kaggle AI Mobile Bridge

Chat with an abliterated AI model running on a **free Kaggle GPU**, from your phone.
The model runs in a Kaggle notebook; the chat app is served by that notebook, so
there is nothing to install on your phone.

---

## Quick start (about 5 minutes)

1. Create a new notebook on [kaggle.com](https://www.kaggle.com/notebooks) (Create → New Notebook).
2. In the right-hand **Settings** panel:
   - **Accelerator:** `GPU T4 x2` (or `GPU T4 x1`)
   - **Internet:** `On`  ← required, the cell downloads the model
3. Paste this in the first cell and run it:

```python
!git clone https://github.com/Anilov69/kaggle-ai-mobile-bridge.git /kaggle/working/kaggle-ai-mobile-bridge 2>/dev/null || true
!python /kaggle/working/kaggle-ai-mobile-bridge/bridge/start.py
```

4. Wait a few minutes (it installs packages, then downloads the model — ~5 GB).
5. When it prints a link like

```
https://something.trycloudflare.com/?t=XXXXXXXXX
```

open that link on your phone and start chatting.

That's it. **Keep the notebook cell running** while you chat.

> The full link contains a random access token. Treat it like a password: anyone who
> has the link can chat with your model while the session is running.

---

## About the model

The default is an **abliterated (uncensored) Qwen3-8B** in `Q4_K_M` quant —
around 5 GB of VRAM, fits a 16 GB T4 comfortably, and generates fast.

**What about Qwen4-35B-A3B-uncensored?**
A 35B-parameter Mixture-of-Experts model is roughly 20 GB+ even in Q4, which does
**not** fit in Kaggle's 16 GB T4 — it would spill into slow CPU memory. The
uncensored Qwen4-35B-A3B you mentioned is mostly offered through hosted APIs,
which would not use your Kaggle GPU at all.

You can try any other abliterated GGUF explicitly:

```python
import os
os.environ["MODEL_REPO"] = "some-user/Some-Model-abliterated-GGUF"
# os.environ["MODEL_FILE"] = "Some-Model.Q4_K_M.gguf"   # optional
!python /kaggle/working/kaggle-ai-mobile-bridge/bridge/start.py
```

---

## Saving your free GPU hours

- **Stop a reply:** the ■ button replaces ➤ while the model is generating.
- **End the session and free the GPU:** app **gear → End session (save GPU)**.
  This stops the model server and releases the GPU. Chat history stays on your phone.
- **Auto-stop when idle:** after 30 minutes with no messages the server shuts
  itself down automatically. Adjust with the `IDLE_TIMEOUT_MIN` environment variable
  (`0` disables it).
- You can always end the session from Kaggle itself: **Stop session** (top right).

Free notebook hours: GPU T4 gets ~30 h/week, and a single session runs at most ~12 h.

---

## How it survives disconnections

Generation is a **server-side job** in the notebook, independent of your phone's
connection. The phone streams tokens by position, and if the connection drops
it reconnects and continues from the last token — no lost or duplicated text.

If the notebook itself stops, the app shows **offline**. Run the cell again and
open the new link (it gets a new random address each session).

---

## What's inside

```
kaggle-ai-mobile-bridge/
├── web/
│   ├── index.html            mobile chat app (in one file)
│   ├── manifest.webmanifest  installable PWA
│   ├── sw.js                 offline app shell
│   └── icon.svg
├── bridge/
│   ├── server.py             FastAPI: jobs, resumable SSE stream, stop, session stop
│   ├── start.py              one-cell launcher: deps, model, server, tunnel
│   └── requirements.txt
└── README.md
```

**Optional settings** (environment variables): `MODEL_REPO`, `MODEL_FILE`,
`N_CTX` (default 8192), `N_GPU_LAYERS` (default -1 = all), `IDLE_TIMEOUT_MIN`
(default 30), `PORT` (default 8000).

---

## Security note

This is a personal bridge, not a public service. It runs on plain Cloudflare
quick-tunnel (HTTPS, random URL) and protects the API with a random token in the
printed link. Don't share the link.
