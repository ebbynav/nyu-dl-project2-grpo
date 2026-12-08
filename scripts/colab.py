"""Run training and evaluation on a Colab GPU from a local terminal with the Google Colab CLI.

One-time setup:  uv tool install google-colab-cli   (then run `colab usage` once to sign in)

    python scripts/colab.py up                       start a GPU session; upload code and data; pip install (setup)
    python scripts/colab.py sync                     upload src/ and scripts/pipelines/ (rerun after every edit)
    python scripts/colab.py data                     (re)upload data/*.csv
    python scripts/colab.py setup                    pip install -r requirements-gpu.txt on the VM (detached)
    python scripts/colab.py putdir DIR               upload a local directory (an adapter, RFT data) to the same path
    python scripts/colab.py start RUN MODULE [ARGS]  run `python -m MODULE ARGS` detached; log in runs/RUN/train.log
    python scripts/colab.py sh RUN SCRIPT [ARGS]     run `bash SCRIPT ARGS` (scripts/pipelines/*.sh) detached, same log
    python scripts/colab.py follow RUN [RUN...]      print new log lines until the runs exit, then fetch them
    python scripts/colab.py fetch RUN [--all]        download runs/RUN (without checkpoint-* unless --all)
    python scripts/colab.py status                   supervisor state and running jobs
    python scripts/colab.py gpu                      nvidia-smi on the VM
    python scripts/colab.py down                     stop the session (stops compute-unit billing)

Example:
    python scripts/colab.py start grpo_x src.grpo --out runs/grpo_x --init-adapter runs/sft_x/adapter --use-vllm
    python scripts/colab.py follow grpo_x

How it works (from Project 1): Colab prunes a VM a few minutes after its kernel goes idle, even while detached
processes run, so `up` starts a supervisor cell that keeps the kernel busy. Later commands hand it small job files
uploaded into /content/proj/queue (the Contents API works while the kernel is busy). Jobs run as detached processes.
`follow` and `status` only download files, so stopping them does not affect the VM. The supervisor exits, and
Colab releases the VM, after IDLE_EXIT seconds without a running job. The VM also needs this Mac awake:
keep the lid open (caffeinate blocks idle sleep while the supervisor is connected).

Environment: COLAB_SESSION (default dl2), COLAB_GPU (default A100).
"""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSION = os.environ.get("COLAB_SESSION", "dl2")
GPU = os.environ.get("COLAB_GPU", "A100,G4,L4")
REMOTE = "/content/proj"
IDLE_EXIT = 30 * 60
SUPERVISOR_LOG = ROOT / "runs" / f".supervisor-{SESSION}.log"


def colab(*args, check=True, timeout=None):
    cmd = ["colab", *args]
    print("$", " ".join(cmd), flush=True)
    try:
        return subprocess.run(cmd, check=check, timeout=timeout).returncode
    except subprocess.TimeoutExpired:  # the CLI can hang after a failed websocket connect
        print(f"[colab.py] killed after {timeout}s", flush=True)
        return 124


def remote_python(code, timeout=600, attempts=3):
    """Run Python source on the kernel. Only usable before the supervisor holds the kernel."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    try:
        for attempt in range(1, attempts + 1):
            if colab("exec", "-s", SESSION, "--timeout", str(timeout), "-f", f.name,
                     check=False, timeout=timeout + 30) == 0:
                return
            if attempt < attempts:
                print(f"[colab.py] colab exec failed, retrying ({attempt}/{attempts - 1})", flush=True)
                time.sleep(10)
        sys.exit(f"colab exec failed {attempts} times")
    finally:
        os.unlink(f.name)


def download(remote, local, timeout=120, attempts=1):
    """True if downloaded, None if the file doesn't exist (yet), False if every attempt failed."""
    for _ in range(attempts):
        try:
            r = subprocess.run(["colab", "download", "-s", SESSION, remote, str(local)],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        if r.returncode == 0:
            return True
        if "not found" in (r.stdout + r.stderr).lower():
            return None
    return False


def upload(local, remote, timeout=300, attempts=3):
    for _ in range(attempts):
        try:
            r = subprocess.run(["colab", "upload", "-s", SESSION, str(local), remote],
                               capture_output=True, text=True, timeout=timeout)
            if r.returncode == 0:
                return
        except subprocess.TimeoutExpired:
            pass
        time.sleep(5)
    sys.exit(f"upload of {local} failed {attempts} times")


def read_remote(remote, timeout=120):
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "f"
        return local.read_text() if download(remote, local, timeout) else None


# The supervisor cell. It runs in the kernel while there is work, which keeps Colab from pruning the VM.
SUPERVISOR = r'''
import glob, hashlib, json, os, shlex, shutil, subprocess, sys, tarfile, time, traceback
os.chdir(REMOTE)
os.makedirs("queue", exist_ok=True)
os.makedirs("runs", exist_ok=True)

def alive(pid):
    try:
        state = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    if state == "Z":
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        return False
    return True

def running():
    return [os.path.dirname(f) for f in glob.glob("runs/*/pid")
            if not os.path.exists(os.path.join(os.path.dirname(f), "exit_code")) and alive(int(open(f).read()))]

def launch(run_dir, cmd):
    """Detached shell command, output to run_dir/train.log, exit status to run_dir/exit_code."""
    if os.path.exists(f"{run_dir}/pid") and alive(int(open(f"{run_dir}/pid").read())):
        return f"{run_dir} is already running, not started again"
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(f"{run_dir}/exit_code"):
        os.remove(f"{run_dir}/exit_code")
    script = f"({cmd}) >> {run_dir}/train.log 2>&1; echo $? > {run_dir}/exit_code"
    p = subprocess.Popen(["/bin/bash", "-c", script], stdin=subprocess.DEVNULL, start_new_session=True,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    open(f"{run_dir}/pid", "w").write(str(p.pid))
    return f"{run_dir} started (pid {p.pid}): {cmd}"

def assemble(parts, sha256, dest):
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    sha = hashlib.sha256()
    with open(dest + ".tmp", "wb") as out:
        for p in parts:
            data = open(p, "rb").read(); sha.update(data); out.write(data); os.remove(p)
    assert sha.hexdigest() == sha256, "checksum mismatch after upload"
    os.replace(dest + ".tmp", dest)

def handle(job):
    kind = job["kind"]
    if kind == "sync":
        shutil.rmtree("src", ignore_errors=True)
        tarfile.open("queue/code.tgz").extractall(".", filter="data")
        os.remove("queue/code.tgz")
        return f"synced: {sorted(os.listdir('src'))}"
    if kind == "untar":
        assemble(job["parts"], job["sha256"], "queue/upload.tgz")
        tarfile.open("queue/upload.tgz").extractall(".", filter="data")
        os.remove("queue/upload.tgz")
        return f"extracted into {job['what']}"
    if kind == "run":
        return launch(f"runs/{job['run']}", job["cmd"])
    if kind == "pack":
        run = job["run"]
        out = f"queue/{run}.tgz"
        skip = (lambda t: None if "/checkpoint-" in t.name and not job.get("all") else t)
        with tarfile.open(out, "w:gz") as tar:
            tar.add(f"runs/{run}", f"runs/{run}", filter=skip)
        return f"{out} {os.path.getsize(out):,} bytes"
    if kind == "ps":
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout
        return f"running: {running()}\n{gpu}"
    raise ValueError(f"unknown job kind {kind!r}")

print("supervisor started", flush=True)
last_busy = time.time()
unreadable = {}  # spec -> first time it failed to parse (an upload may still be in progress)
while True:
    for spec in sorted(glob.glob("queue/*.json")):
        try:
            job = json.load(open(spec))
        except (ValueError, OSError) as e:
            first = unreadable.setdefault(spec, time.time())
            if time.time() - first > 60:
                print(f"FAILED: unreadable job spec {spec} ({e!r}, {os.path.getsize(spec)} bytes)", flush=True)
                os.replace(spec, spec + ".bad")
                with open(spec[:-len(".json")] + ".done", "w") as f:
                    f.write(f"FAILED: unreadable job spec ({e!r})")
            continue
        unreadable.pop(spec, None)
        print(f"job {spec}: {job.get('kind')} {job.get('run', '')}", flush=True)
        os.remove(spec)
        try:
            result = handle(job)
        except Exception:
            result = "FAILED\n" + traceback.format_exc()
        print(result, flush=True)
        with open(spec[:-len(".json")] + ".done", "w") as f:
            f.write(result)
    with open("queue/heartbeat", "w") as f:
        f.write(str(time.time()))
    if running():
        last_busy = time.time()
    elif time.time() - last_busy > IDLE_EXIT:
        print("no jobs for a while, exiting so Colab can release the VM", flush=True)
        break
    time.sleep(5)
'''


def supervisor_alive():
    beat = read_remote(f"{REMOTE}/queue/heartbeat")
    return beat is not None and abs(time.time() - float(beat)) < 300


def ensure_supervisor():
    if supervisor_alive():
        return
    code = f"REMOTE = {REMOTE!r}\nIDLE_EXIT = {IDLE_EXIT}\n" + SUPERVISOR
    path = Path(tempfile.gettempdir()) / f"colab-supervisor-{SESSION}.py"
    path.write_text(code)
    SUPERVISOR_LOG.parent.mkdir(exist_ok=True)
    for _ in range(3):
        print(f"[colab.py] starting the supervisor (log: {SUPERVISOR_LOG})", flush=True)
        with open(SUPERVISOR_LOG, "a") as log:
            proc = subprocess.Popen(["colab", "exec", "-s", SESSION, "--timeout", str(7 * 24 * 3600), "-f", str(path)],
                                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        for _ in range(12):
            time.sleep(10)
            if supervisor_alive():
                if sys.platform == "darwin":  # no idle sleep while connected
                    subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(proc.pid)], start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
        proc.kill()
    sys.exit("the supervisor did not start; check the session with `colab status`")


def submit_job(kind, wait=600, quiet=False, **job):
    ensure_supervisor()
    name = f"{time.time_ns()}-{kind}"
    text = json.dumps({"kind": kind, **job})
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / f"{name}.json"
        spec.write_text(text)
        for _ in range(3):  # read the spec back: an upload can report success yet leave nothing usable
            upload(spec, f"{REMOTE}/queue/{name}.json")
            back = read_remote(f"{REMOTE}/queue/{name}.json")
            done = read_remote(f"{REMOTE}/queue/{name}.done")
            if back == text or done is not None:  # either intact, or already taken by the supervisor
                break
            print(f"[colab.py] job spec did not arrive intact ({None if back is None else len(back)} bytes), "
                  f"uploading again", flush=True)
        else:
            sys.exit(f"could not deliver the {kind} job spec")
    start = time.time()
    last_check = start
    while time.time() - start < wait:
        result = read_remote(f"{REMOTE}/queue/{name}.done")
        if result is not None:
            if not quiet:
                print(result, flush=True)
            if result.startswith("FAILED"):
                sys.exit(f"{kind} job failed")
            return result
        if time.time() - last_check > 60:
            last_check = time.time()
            if not supervisor_alive():
                sys.exit(f"{kind} job: the supervisor stopped (no heartbeat); see {SUPERVISOR_LOG}")
        time.sleep(5)
    queued = read_remote(f"{REMOTE}/queue/{name}.json") is not None
    sys.exit(f"{kind} job not finished after {wait}s (spec {'still queued' if queued else 'taken'}); "
             f"see {SUPERVISOR_LOG}")


def put_archive(archive, what, chunk=16 * 2**20):
    """Upload a .tgz in chunks (big single uploads fail); the supervisor reassembles and extracts it in REMOTE."""
    ensure_supervisor()
    sha = hashlib.sha256()
    parts = []
    prefix = f"{time.time_ns()}-up"
    with tempfile.TemporaryDirectory() as tmp, open(archive, "rb") as f:
        while data := f.read(chunk):
            sha.update(data)
            part = Path(tmp) / f"{prefix}.part{len(parts):03d}"
            part.write_bytes(data)
            upload(part, f"{REMOTE}/queue/{part.name}")
            parts.append(f"queue/{part.name}")
    submit_job("untar", wait=900, parts=parts, sha256=sha.hexdigest(), what=what)


def tar_paths(paths, archive):
    with tarfile.open(archive, "w:gz") as tar:
        for p in paths:
            p = Path(p).resolve()
            tar.add(p, p.relative_to(ROOT).as_posix(), filter=lambda t: None if "__pycache__" in t.name else t)


def cmd_up():
    """COLAB_GPU may list fallbacks, e.g. A100,G4,L4: the first one Colab can assign is used."""
    for gpu in GPU.split(","):
        if colab("new", "-s", SESSION, "--gpu", gpu, check=False, timeout=300) == 0:
            print(f"[colab.py] session {SESSION} on {gpu}", flush=True)
            break
    else:
        sys.exit(f"no GPU available among {GPU}")
    remote_python(
        "import subprocess, os\n"
        f"os.makedirs({REMOTE!r}, exist_ok=True)\n"
        "print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],"
        " capture_output=True, text=True).stdout, 'CPUs:', os.cpu_count())\n")
    ensure_supervisor()
    cmd_sync()
    cmd_data()
    cmd_setup()
    colab("usage", check=False)


def cmd_sync():
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "code.tgz"
        tar_paths([ROOT / "src", ROOT / "scripts" / "pipelines", *sorted((ROOT / "scripts").glob("*.py")),
                   ROOT / "requirements.txt", ROOT / "requirements-gpu.txt"], archive)
        ensure_supervisor()
        upload(archive, f"{REMOTE}/queue/code.tgz")
    submit_job("sync")


def cmd_data():
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "data.tgz"
        tar_paths(sorted((ROOT / "data").glob("*.csv")), archive)
        put_archive(archive, "data")


def cmd_setup():
    cmd = ("pip install -q -r requirements-gpu.txt && pip install -q -r requirements.txt && "
           "python -c 'import vllm, trl, transformers, torch; print(\"vllm\", vllm.__version__, \"trl\", trl.__version__,"
           " \"transformers\", transformers.__version__, \"torch\", torch.__version__)' && pip freeze > runs/setup/freeze.txt")
    submit_job("run", run="setup", cmd=cmd)
    cmd_follow("setup")


def cmd_putdir(*dirs):
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "dir.tgz"
        tar_paths(dirs, archive)
        put_archive(archive, ", ".join(dirs))


def cmd_start(run, module, *args):
    import shlex

    submit_job("run", run=run, cmd=f"python -u -m {module} {shlex.join(args)}")


def cmd_sh(run, script, *args):
    """Run a synced shell pipeline (scripts/pipelines/*.sh) as one detached job, so the VM never waits on us."""
    import shlex

    submit_job("run", run=run, cmd=f"bash {shlex.quote(script)} {shlex.join(args)}")


def cmd_follow(*runs, interval=20, fetch=True, startup=900):
    """Exit status 1 if a run fails, or never starts writing its log within `startup` seconds."""
    seen = {run: None for run in runs}
    pending = set(runs)
    failed = []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        while pending:
            for run in sorted(pending):
                log = Path(tmp) / f"{run}.log"
                if seen[run] is None and time.time() - t0 > startup:
                    print(f"[{run}] no log after {startup}s: the job never started", flush=True)
                    pending.discard(run)
                    failed.append(run)
                    continue
                if download(f"{REMOTE}/runs/{run}/train.log", log):
                    lines = log.read_text(errors="replace").splitlines()
                    start = max(0, len(lines) - 5) if seen[run] is None else seen[run]
                    for line in lines[start:]:
                        print(f"[{run}] {line}" if len(runs) > 1 else line, flush=True)
                    seen[run] = len(lines)
                code = read_remote(f"{REMOTE}/runs/{run}/exit_code")
                if code is not None:
                    print(f"[{run}] exited with code {code.strip()}", flush=True)
                    pending.discard(run)
                    if code.strip() != "0":
                        failed.append(run)
                    if fetch:
                        cmd_fetch(run)
            if pending:
                time.sleep(interval)
    if failed:
        sys.exit(f"failed: {' '.join(failed)}")


def cmd_fetch(run, *flags):
    result = submit_job("pack", run=run, all="--all" in flags, quiet=True)
    print(result.strip())
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / f"{run}.tgz"
        if not download(f"{REMOTE}/queue/{run}.tgz", local, timeout=900, attempts=3):
            sys.exit(f"download of {run}.tgz failed")
        with tarfile.open(local) as tar:
            tar.extractall(ROOT, filter="data")
    print(f"[{run}] saved to {ROOT / 'runs' / run}")


def cmd_status():
    print(f"supervisor: {'alive' if supervisor_alive() else 'NOT running'}")
    if supervisor_alive():
        submit_job("ps", wait=120)


def cmd_gpu():
    submit_job("ps", wait=120)


def cmd_down():
    colab("stop", "-s", SESSION)


COMMANDS = {"up": cmd_up, "sync": cmd_sync, "data": cmd_data, "setup": cmd_setup, "putdir": cmd_putdir,
            "start": cmd_start, "sh": cmd_sh, "follow": cmd_follow, "fetch": cmd_fetch, "status": cmd_status, "gpu": cmd_gpu,
            "down": cmd_down}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    t0 = time.time()
    COMMANDS[sys.argv[1]](*sys.argv[2:])
    print(f"done in {time.time() - t0:.0f}s")
