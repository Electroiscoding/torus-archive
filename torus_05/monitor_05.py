import glob
import json
import os
import re
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tiktoken
import torch

import sys
sys.path.insert(0, "/root/ipc_lab")
from models.torus_05 import Torus05LM

LOG_PATH = "/root/ipc_lab/results/train_05.log"
SHARD_DIR = "/root/ipc_lab/data_05_20b"
CKPT_DIR = "/root/ipc_lab/checkpoints_05"

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Torus 0.5 · War Room</title>
<style>
  :root { --bg:#08090c; --card:#101319; --border:#1e2430; --text:#e5e7eb; --muted:#71717a; --ok:#34d399; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; background:var(--bg); color:var(--text); padding:20px; max-width:980px; margin-inline:auto; }
  h1 { font-size:1.1rem; margin:0 0 4px; font-weight:600; color:#fff; }
  .sub { color:var(--muted); font-size:0.78rem; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin-bottom:14px; }
  .stat { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px; }
  .stat .k { color:var(--muted); font-size:0.7rem; text-transform:uppercase; }
  .stat .v { font-size:1.0rem; margin-top:4px; color:var(--ok); font-weight:600; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:14px; margin-bottom:14px; }
  .title { font-size:0.78rem; color:#a1a1aa; margin-bottom:8px; text-transform:uppercase; letter-spacing:0.04em; }
  pre { margin:0; white-space:pre-wrap; word-break:break-word; font-size:0.78rem; line-height:1.45; max-height:320px; overflow-y:auto; color:#d4d4d8; }
  .row { display:flex; gap:8px; }
  input { flex:1; background:#050608; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-family:inherit; font-size:0.84rem; }
  button { background:#fff; color:#08090c; border:none; border-radius:6px; padding:8px 14px; font-weight:700; cursor:pointer; font-family:inherit; font-size:0.82rem; }
  button:disabled { opacity:0.5; cursor:wait; }
</style>
</head>
<body>
  <h1>Torus 0.5 · War Room (464M · 20B Clean Tokens)</h1>
  <div class="sub">100% Full-Gradient Backprop · Progressive Circular Warmup (1 → 2 loops) · Auto-refreshes every 5s</div>

  <div class="grid">
    <div class="stat"><div class="k">Step</div><div class="v" id="step">—</div></div>
    <div class="stat"><div class="k">Loops / Shard</div><div class="v" id="phase">—</div></div>
    <div class="stat"><div class="k">Train Loss / PPL</div><div class="v" id="loss">—</div></div>
    <div class="stat"><div class="k">Val PPL</div><div class="v" id="ppl">—</div></div>
    <div class="stat"><div class="k">Throughput</div><div class="v" id="tps">—</div></div>
    <div class="stat"><div class="k">ETA</div><div class="v" id="eta">—</div></div>
    <div class="stat"><div class="k">GPU / Power</div><div class="v" id="gpu">—</div></div>
    <div class="stat"><div class="k">Shards / Ckpts</div><div class="v" id="shards">—</div></div>
  </div>

  <div class="card">
    <div class="title">Training Log (Latest)</div>
    <pre id="logs">Loading...</pre>
  </div>

  <div class="card">
    <div class="title">CPU Checkpoint Probe (Zero GPU Impact)</div>
    <div class="row">
      <input id="prompt" value="Explain why photosynthesis is essential for life on Earth:" />
      <button id="genBtn" onclick="gen()">Generate</button>
    </div>
    <pre id="genOut" style="margin-top:10px; max-height:160px;">Ready.</pre>
  </div>

<script>
async function refresh() {
  try {
    const r = await fetch("/api/status");
    const d = await r.json();
    document.getElementById("step").textContent = d.step || "compiling";
    document.getElementById("phase").textContent = (d.loops || "—") + " / S" + (d.shard ?? "—");
    document.getElementById("loss").textContent = d.loss || "—";
    document.getElementById("ppl").textContent = d.val_ppl || "—";
    document.getElementById("tps").textContent = d.tok_s || "—";
    document.getElementById("eta").textContent = d.eta || "—";
    document.getElementById("gpu").textContent = d.gpu || "—";
    document.getElementById("shards").textContent = (d.shards_ready ?? 0) + "/20 · " + (d.ckpts ?? 0) + " ckpt";
    const el = document.getElementById("logs");
    el.textContent = d.tail || "";
    el.scrollTop = el.scrollHeight;
  } catch (e) {
    document.getElementById("logs").textContent = "Fetch error: " + e;
  }
}
async function gen() {
  const btn = document.getElementById("genBtn");
  const out = document.getElementById("genOut");
  btn.disabled = true;
  out.textContent = "Generating on CPU from latest Torus 0.5 checkpoint...";
  try {
    const r = await fetch("/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({prompt: document.getElementById("prompt").value})
    });
    const d = await r.json();
    out.textContent = d.text || d.error || "No output";
  } catch (e) {
    out.textContent = String(e);
  } finally {
    btn.disabled = false;
  }
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""

_ENC = tiktoken.get_encoding("gpt2")
_CACHED_MODEL = None
_CACHED_PATH = None


def get_gpu_summary() -> str:
    try:
        out = subprocess.check_output(["amd-smi", "metric", "--json"], text=True, timeout=3)
        data = json.loads(out)
        item = data["gpu_data"][0] if isinstance(data, dict) else data[0]
        gfx = item.get("usage", {}).get("gfx_activity", {}).get("value", "?")
        pwr = item.get("power", {}).get("socket_power", {}).get("value", "?")
        return f"{gfx}% · {pwr}W"
    except Exception:
        return "n/a"


def parse_status() -> dict:
    shards = glob.glob(os.path.join(SHARD_DIR, "shard_*.bin"))
    ckpts = glob.glob(os.path.join(CKPT_DIR, "*.pt"))
    res = {
        "step": None,
        "loops": None,
        "shard": None,
        "loss": None,
        "val_ppl": None,
        "tok_s": None,
        "eta": None,
        "gpu": get_gpu_summary(),
        "shards_ready": len(shards),
        "ckpts": len(ckpts),
        "tail": "",
    }
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        res["tail"] = "\n".join(lines[-45:])
        for line in reversed(lines):
            m = re.search(
                r"step (\d+/\d+) \| loops (\d+) \| shard (\d+) \| loss ([\d.]+) \| ppl ([\d.]+) \| lr [^|]+ \| ([\d,]+ tok/s) \| eta ([\d.]+h)",
                line,
            )
            if m:
                res["step"] = m.group(1)
                res["loops"] = m.group(2)
                res["shard"] = m.group(3)
                res["loss"] = f"{m.group(4)} (ppl {m.group(5)})"
                res["tok_s"] = m.group(6)
                res["eta"] = m.group(7)
                break
        for line in reversed(lines):
            m = re.search(r"val_ppl ([\d.]+)", line)
            if m:
                res["val_ppl"] = m.group(1)
                break
    return res


def cpu_generate(prompt: str) -> str:
    global _CACHED_MODEL, _CACHED_PATH
    ckpts = sorted(glob.glob(os.path.join(CKPT_DIR, "torus_05_step*.pt")))
    best = os.path.join(CKPT_DIR, "torus_05_best.pt")
    target = ckpts[-1] if ckpts else (best if os.path.exists(best) else None)
    if not target:
        return "No Torus 0.5 checkpoint saved yet."
    if _CACHED_PATH != target or _CACHED_MODEL is None:
        torch.set_num_threads(16)
        m = Torus05LM().to(dtype=torch.float32)
        ckpt = torch.load(target, map_location="cpu", weights_only=False)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
        m.load_state_dict(sd, strict=True)
        m.eval()
        _CACHED_MODEL = m
        _CACHED_PATH = target
    ids = torch.tensor([_ENC.encode_ordinary(prompt)], dtype=torch.long)
    with torch.no_grad():
        out, _, _ = _CACHED_MODEL.generate(ids, max_new_tokens=20, temperature=0.55, top_k=35, rep_penalty=1.15, early_exit_conf=0.0)
    return f"[{os.path.basename(target)}]\n" + _ENC.decode(out[0].tolist())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/api/status":
            body = json.dumps(parse_status()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    def do_POST(self):
        if self.path == "/api/generate":
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                prompt = json.loads(raw).get("prompt", "Hello")
                txt = cpu_generate(prompt)
                body = json.dumps({"text": txt}).encode("utf-8")
            except Exception as e:
                body = json.dumps({"error": str(e)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
