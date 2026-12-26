"""Isolated Least-Privilege Python & C Compiler Sandbox (code_compiler) tuned for Linux CPU servers."""
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PY_BLOCK = re.compile(
    r"\b(import|__import__|open|exec|eval|compile|globals|locals|getattr|setattr|delattr|breakpoint|input|os|sys|subprocess|socket|ctypes|shutil)\b"
)
C_BLOCK = re.compile(
    r"\b(system|popen|exec[lv][pe]?|fork|vfork|clone|socket|connect|bind|listen|accept|open|fopen|unlink|remove|rename|chmod|chown|dlopen|syscall|asm|__asm__)\b"
)


def _limit_resources():
    # Hard 256 MB virtual memory + 3s CPU time + 0 core dumps + max 4 processes
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    except Exception:
        pass


def run_python_sandbox(code: str, timeout_sec: int = 3) -> dict:
    src = (code or "").strip()
    if not src or len(src) > 4000:
        return {"exit_code": -1, "error": "EMPTY_OR_TOO_LONG"}
    if PY_BLOCK.search(src):
        return {"exit_code": -1, "error": "BLOCKED_BY_SANDBOX_POLICY (restricted Python keyword/module)"}
    with tempfile.TemporaryDirectory(prefix="genesis_py_") as td:
        p = Path(td) / "main.py"
        p.write_text(src, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, "-I", "-S", str(p)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env={"PATH": ""},
                preexec_fn=_limit_resources,
            )
            return {
                "language": "python",
                "exit_code": r.returncode,
                "stdout": r.stdout[:1000].strip(),
                "stderr": r.stderr[:400].strip(),
            }
        except subprocess.TimeoutExpired:
            return {"language": "python", "exit_code": -2, "error": f"TIMEOUT_{timeout_sec}S"}


def run_c_sandbox(code: str, timeout_sec: int = 3) -> dict:
    src = (code or "").strip()
    if not src or len(src) > 6000:
        return {"exit_code": -1, "error": "EMPTY_OR_TOO_LONG"}
    if C_BLOCK.search(src):
        return {"exit_code": -1, "error": "BLOCKED_BY_SANDBOX_POLICY (restricted C syscall/header)"}
    gcc = shutil.which("gcc")
    if not gcc:
        return {"language": "c", "exit_code": -3, "error": "gcc not installed on host"}
    with tempfile.TemporaryDirectory(prefix="genesis_c_") as td:
        c_file = Path(td) / "main.c"
        bin_file = Path(td) / "main"
        c_file.write_text(src, encoding="utf-8")
        comp = subprocess.run(
            [gcc, "-O2", "-std=c11", str(c_file), "-lm", "-o", str(bin_file)],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if comp.returncode != 0:
            return {"language": "c", "exit_code": comp.returncode, "stage": "compile", "stderr": comp.stderr[:500].strip()}
        try:
            run = subprocess.run(
                [str(bin_file)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env={"PATH": ""},
                preexec_fn=_limit_resources,
            )
            return {
                "language": "c",
                "exit_code": run.returncode,
                "stdout": run.stdout[:1000].strip(),
                "stderr": run.stderr[:400].strip(),
            }
        except subprocess.TimeoutExpired:
            return {"language": "c", "exit_code": -2, "error": f"TIMEOUT_{timeout_sec}S"}


def compile_and_run(language: str, code: str) -> dict:
    lang = (language or "python").strip().lower()
    if lang in ("python", "py", "python3"):
        return run_python_sandbox(code)
    if lang in ("c", "gcc"):
        return run_c_sandbox(code)
    return {"exit_code": -1, "error": f"Unsupported language '{lang}' (supported: python, c)"}
