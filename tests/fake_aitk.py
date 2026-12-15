"""A stand-in ai-toolkit checkout: run.py imitates training (tqdm output, checkpoints, samples, resume)
and the inference engine (engine.json + POST /generate), so the real local runner code is exercised."""

from __future__ import annotations

from pathlib import Path

RUN_PY = r'''
import glob, json, os, re, sys, time

cfg_path = sys.argv[1]
with open(cfg_path) as f:
    text = f.read()
here = os.path.dirname(os.path.abspath(__file__))

if '"InferenceEngine"' in text:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from PIL import Image

    conf = json.loads(text)
    job = conf["config"]["process"][0]["engine"]["job_folder"]
    outdir = os.path.join(job, "outputs")
    os.makedirs(outdir, exist_ok=True)
    counter = [0]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.headers.get("X-Engine-Token") != "tok":
                self.send_response(401); self.end_headers(); return
            model, sample = body["model"], body["sample"]
            assert model["arch"] == "krea2" and model["name_or_path"] == "krea/Krea-2-Turbo", model
            for l in model.get("loras", []):
                assert os.path.exists(l["path"]), l
            counter[0] += 1
            path = os.path.join(outdir, f"{counter[0]:04d}.png")
            Image.new("RGB", (32, 32), (counter[0] * 20 % 255, 80, 120)).save(path)
            data = json.dumps({"status": "done", "results": [{"path": path}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    with open(os.path.join(job, "engine.json.tmp"), "w") as f:
        json.dump({"host": "127.0.0.1", "port": srv.server_address[1], "token": "tok"}, f)
    os.replace(os.path.join(job, "engine.json.tmp"), os.path.join(job, "engine.json"))
    print("engine ready", flush=True)
    srv.serve_forever()

import yaml
conf = yaml.safe_load(text)
name = conf["config"]["name"]
proc = conf["config"]["process"][0]
assert proc["model"]["arch"] == "krea2"
ds = proc["datasets"][0]["folder_path"]
if not glob.glob(os.path.join(ds, "*.txt")):
    print("no captions in " + ds, flush=True); sys.exit(2)
out = os.path.join(proc["training_folder"], name)
os.makedirs(os.path.join(out, "samples"), exist_ok=True)
total, every = proc["train"]["steps"], proc["save"]["save_every"]
done = [int(m.group(1)) for p in glob.glob(os.path.join(out, name + "_*.safetensors"))
        for m in [re.search(r"_(\d{9})\.safetensors$", p)] if m]
start = max(done) if done else 0
if start:
    print(f"Found step {start} in metadata, starting from there", flush=True)
fail_marker = os.path.join(here, "FAIL_ONCE")
for step in range(start + 1, total + 1):
    sys.stdout.write(f"\r{name}:  {100 * step // total}%|#| {step}/{total} [00:01<00:01,  9.9it/s, lr: 1.0e-04 loss: {1.0 / step:.3e}]")
    sys.stdout.flush()
    time.sleep(0.002)
    if step % every == 0 or step == total:
        print(f"\nGenerating Images: 2/2 [00:01<00:00]", flush=True)
        for j in range(2):
            open(os.path.join(out, "samples", f"1734300000__{step:09d}_{j}.jpg"), "wb").write(b"\xff\xd8fake")
        if step < total:
            open(os.path.join(out, f"{name}_{step:09d}.safetensors"), "wb").write(b"ckpt")
    if os.path.exists(fail_marker) and step == every:
        os.remove(fail_marker)
        print("\nCUDA error: simulated crash", flush=True)
        sys.exit(1)
open(os.path.join(out, name + ".safetensors"), "wb").write(b"final-lora")
print("\nSaved final model", flush=True)
'''


def make_fake_aitk(root: Path) -> Path:
    (root / "extensions_built_in" / "diffusion_models" / "krea2").mkdir(parents=True)
    (root / "version.py").write_text('VERSION = "0.14.2"\n')
    (root / "run.py").write_text(RUN_PY)
    return root
