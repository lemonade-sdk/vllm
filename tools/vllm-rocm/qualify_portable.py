#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qualify a portable vLLM ROCm tarball (tools/vllm-rocm/build_portable.sh).

Unpacks the tarball and checks it the way a user runs it: through bin/vllm, on a
host with no other ROCm. Static checks need no GPU; the rest serve a small model
on the host's AMD GPU. Exits non-zero if any check fails.

    qualify_portable.py vllm-portable-<version>-x86_64.tar.gz [--static]
"""

import argparse
import email
import glob
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

# Set by a host ROCm install or a CI image; the tarball must not depend on them.
HOST_ENV = ("LD_LIBRARY_PATH", "ROCM_PATH", "ROCM_HOME", "HIP_PATH", "PYTHONPATH")
HOST_ENV += ("PYTHONUSERBASE", "PYTHONNOUSERSITE", "PYTHONSAFEPATH")
# Libraries the tarball ships: one mapped from anywhere else came from the host.
BUNDLED_LIBS = ("libamd", "libhip", "libhsa", "libroc", "libMIOpen", "libtorch")
# AITER ships prebuilt kernels for these: serve through them as well.
AITER_ARCHS = ("gfx942", "gfx950")
# The server is local: a proxy from the environment must not get its requests.
urlopen = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
failed = []


def check(name, fn, *args, **kwargs):
    try:
        detail = fn(*args, **kwargs)
    except Exception as e:  # report every check: one failure must not hide the rest
        failed.append(name)
        print(f"FAIL {name}: {e}", flush=True)
    else:
        print(f"PASS {name}" + (f": {detail}" if detail else ""), flush=True)
        return detail


def norm(name):
    return name.lower().replace("_", "-").replace(".", "-")


def metadata(sp):
    """{normalized distribution name: its METADATA} for site-packages."""
    out = {}
    for path in glob.glob(f"{sp}/*.dist-info/METADATA"):
        with open(path, encoding="utf-8") as f:
            msg = email.message_from_file(f)
        out[norm(msg["Name"])] = msg
    return out


def verify_sha256(tarball):
    with open(tarball + ".sha256", encoding="utf-8") as f:
        want = f.read().split()[0]
    digest = hashlib.sha256()
    with open(tarball, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    assert digest.hexdigest() == want, "the tarball is not the one that was built"


def static_layout(root):
    for rel in ("bin/vllm", "bin/python3"):
        assert os.access(f"{root}/{rel}", os.X_OK), f"{rel} is not executable"
    for path in glob.glob(f"{root}/bin/*"):
        with open(path, "rb") as f:
            head = [f.readline() for _ in range(3)]
        absolute = head[0].startswith(b"#!/") and b"python" in head[0]
        for line in head[1:]:
            relative = line.startswith(b"'''exec' \"$(dirname ")
            absolute |= line.startswith(b"'''exec' ") and not relative
        assert not absolute, f"{path} runs the build machine's python"


def static_pins(dists, requires):
    """The wheel pins the builds it was compiled against: each must be shipped."""
    pins = {}
    for req in requires:
        name, pinned, version = req.partition("==")
        if pinned and not set(req) & set(" ;"):
            pins[norm(name.partition("[")[0])] = version
    assert "torch" in pins, "the vLLM wheel pins no torch build"
    bad = {n: v for n, v in pins.items() if n not in dists or dists[n]["Version"] != v}
    assert not bad, f"pinned by vLLM but not shipped: {bad}"
    return f"{len(pins)} pins, torch {pins['torch']}"


def static_kpacks(sp):
    """GPU code objects sit in hidden .kpack dirs, easy to lose when repackaging."""
    declared = set()
    for record in glob.glob(f"{sp}/*.dist-info/RECORD"):
        with open(record, encoding="utf-8") as f:
            declared.update(line.split(",")[0] for line in f if ".kpack," in line)
    assert declared, "no wheel declares a .kpack"
    missing = [p for p in declared if not os.path.getsize(f"{sp}/{p}")]
    assert not missing, f"empty: {missing}"
    return f"{len(declared)} kpacks"


def static_archs(sp, archs):
    with open(f"{sp}/vllm/_C_stable_libtorch.abi3.so", "rb") as f:
        blob = f.read()
    missing = [a for a in archs if f"amdhsa--{a}".encode() not in blob]
    assert archs and not missing, f"vLLM has no kernels for {missing or 'any arch'}"
    return " ".join(archs)


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in HOST_ENV}
    return env | extra


def run(*cmd, cwd=None, **env):
    kwargs = dict(cwd=cwd, capture_output=True, text=True, timeout=300)
    proc = subprocess.run(cmd, env=clean_env(**env), **kwargs)
    assert not proc.returncode, f"exit {proc.returncode}: {proc.stderr[-2000:]}"
    return proc.stdout


def gpu_arch(root, archs):
    code = "import torch; print(torch.cuda.get_device_properties(0).gcnArchName)"
    arch = run(f"{root}/bin/python3", "-I", "-c", code).split(":")[0].strip()
    assert arch in archs, f"this GPU is {arch}; the tarball is built for {archs}"
    return arch


def shadowing(root, sp):
    """~/.local, PYTHONPATH and the current directory must not shadow the bundle."""
    with tempfile.TemporaryDirectory() as home:
        user = f"{home}/.local/lib/{os.path.basename(os.path.dirname(sp))}"
        fakes = f"{user}/site-packages/torch", f"{home}/path/torch", f"{home}/vllm"
        for package in fakes:
            os.makedirs(package)
            with open(f"{package}/__init__.py", "w") as f:
                f.write("raise ImportError('not the bundled package')\n")
        env = dict(HOME=home, PYTHONPATH=f"{home}/path")
        run(f"{root}/bin/vllm", "--version", cwd=home, **env)


def post(url, **body):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    return urlopen(req, timeout=300)


def completion(base):
    """Greedy decoding has one right answer here, and must give it twice."""
    ask = dict(
        model="m", prompt="The capital of France is", max_tokens=8, temperature=0
    )
    texts = [
        json.load(post(f"{base}/completions", **ask))["choices"][0]["text"]
        for _ in range(2)
    ]
    assert "Paris" in texts[0], f"wrong answer: {texts[0]!r}"
    assert texts[0] == texts[1], f"not deterministic: {texts}"
    return repr(texts[0])


def chat(base):
    ask = [{"role": "user", "content": "What is 2+2? Answer with one number."}]
    resp = post(
        f"{base}/chat/completions", model="m", messages=ask, max_tokens=8, temperature=0
    )
    answer = json.load(resp)["choices"][0]["message"]["content"]
    assert "4" in answer, f"wrong answer: {answer!r}"


def streaming(base):
    resp = post(f"{base}/completions", model="m", prompt="Hi", stream=True)
    events = [line.strip() for line in resp if line.startswith(b"data:")]
    assert events and json.loads(events[0][5:]).get("choices"), f"no text: {events}"
    assert events[-1] == b"data: [DONE]", f"stream ended with {events[-1]}"


def libraries(root, sid):
    """After inference, every ROCm and torch library is the tarball's, loaded once."""
    libs = set()
    for stat in glob.glob("/proc/[0-9]*/stat"):
        try:
            with open(stat) as f:
                if f.read().rsplit(")", 1)[1].split()[3] != str(sid):
                    continue
            with open(os.path.dirname(stat) + "/maps") as f:
                libs.update(line.split()[-1] for line in f if ".so" in line)
        except OSError:  # the process exited
            continue
    ours = {p for p in libs if os.path.basename(p).startswith(BUNDLED_LIBS)}
    assert ours, "the server maps no ROCm library"
    host = sorted(p for p in ours if not os.path.realpath(p).startswith(root + "/"))
    assert not host, f"loaded from the host: {host}"
    smi = {os.path.realpath(p) for p in ours if "libamd_smi" in p}
    assert len(smi) == 1, f"libamd_smi loaded from {sorted(smi)}"
    return f"{len(ours)} libraries"


def serve(root, model, log, tag="", **env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [f"{root}/bin/vllm", "serve", model, "--served-model-name", "m"]
    cmd += ["--host", "127.0.0.1", "--port", str(port), "--max-model-len", "512"]
    cmd += ["--gpu-memory-utilization", "0.3"]
    with open(log, "a") as f:
        proc = subprocess.Popen(
            cmd, env=clean_env(**env), stdout=f, stderr=f, start_new_session=True
        )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 1200
        while True:
            assert proc.poll() is None, f"server exited {proc.returncode}, see {log}"
            assert time.monotonic() < deadline, f"server not ready, see {log}"
            try:
                urlopen(f"{base}/health", timeout=5)
                break
            except OSError:
                time.sleep(2)
        check(f"completion{tag}", completion, f"{base}/v1")
        check(f"chat{tag}", chat, f"{base}/v1")
        check(f"streaming{tag}", streaming, f"{base}/v1")
        check(f"libraries{tag}", libraries, root, proc.pid)
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
                proc.wait(60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tarball")
    parser.add_argument("--static", action="store_true", help="skip the GPU checks")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--log", default="vllm-portable-server.log")
    args = parser.parse_args()

    check("sha256", verify_sha256, args.tarball)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(args.tarball) or ".") as tmp:
        subprocess.run(["tar", "-xzf", args.tarball, "-C", tmp], check=True)
        (root,) = glob.glob(f"{os.path.realpath(tmp)}/*")
        (sp,) = glob.glob(f"{root}/lib/python*/site-packages")
        dists = metadata(sp)
        requires = dists["vllm"].get_all("Requires-Dist")
        archs = [r[13:-1] for r in requires if r.startswith("torch[device-gfx")]
        check("layout", static_layout, root)
        check("pins", static_pins, dists, requires)
        check("kpacks", static_kpacks, sp)
        check("archs", static_archs, sp, archs)
        if not args.static:
            arch = check("gpu arch", gpu_arch, root, archs)
            check("shadowing", shadowing, root, sp)
            log = os.path.abspath(args.log)
            check("server", serve, root, args.model, log)
            if arch in AITER_ARCHS:
                aiter = dict(tag=" (AITER)", VLLM_ROCM_USE_AITER="1")
                check("server (AITER)", serve, root, args.model, log, **aiter)
    sys.exit(f"FAILED: {', '.join(failed)}" if failed else 0)


if __name__ == "__main__":
    main()
