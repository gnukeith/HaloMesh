"""Independent held-out answer keys and a bounded pure-Python evaluator.

Answer keys were written independently of any model output. Code answers run
only inside a short-lived child interpreter with AST restrictions, a minimal
builtins namespace, CPU/address-space limits and a wall-clock timeout; model
text is never executed in the harness process.
"""

from __future__ import annotations

import ast
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile

from .schema import sha256_json

MAX_CODE_BYTES = 64 * 1024
MAX_AST_NODES = 5000
MAX_OUTPUT_BYTES = 4096

_FORBIDDEN_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
    "help",
    "exit",
    "quit",
    "license",
    "credits",
    "copyright",
    "object",
    "super",
    "classmethod",
    "staticmethod",
    "property",
}
_FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Yield,
    ast.YieldFrom,
)

_ALLOWED_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "bytearray": bytearray,
    "bytes": bytes,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "ord": ord,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "NotImplemented": NotImplemented,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "RuntimeError": RuntimeError,
    "ZeroDivisionError": ZeroDivisionError,
    "Exception": Exception,
}


def validate_pure_python(code: str):
    """Return (ok, reason). Rejects imports, dunders, classes and risky builtins."""
    if not isinstance(code, str):
        return False, "code must be a string"
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        return False, "code exceeds size limit"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        return False, f"syntax error: {type(exc).__name__}"
    nodes = 0
    for node in ast.walk(tree):
        nodes += 1
        if nodes > MAX_AST_NODES:
            return False, "code exceeds AST node limit"
        if isinstance(node, _FORBIDDEN_NODES):
            return False, f"forbidden construct: {type(node).__name__}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "dunder attribute access is forbidden"
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            return False, f"forbidden name: {node.id}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, "dunder name is forbidden"
    return True, "ok"


_CHILD_RUNNER = r"""
import io
import json
import resource
import sys

def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))

import ast
_FORBIDDEN_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "memoryview", "help", "exit", "quit", "license", "credits", "copyright",
    "object", "super", "classmethod", "staticmethod", "property",
}
_FORBIDDEN_NODES = (
    ast.Import, ast.ImportFrom, ast.ClassDef, ast.AsyncFunctionDef,
    ast.Await, ast.AsyncFor, ast.AsyncWith, ast.Yield, ast.YieldFrom,
)

def _validate(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        return False, "syntax error: " + type(exc).__name__
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > 5000:
            return False, "code exceeds AST node limit"
        if isinstance(node, _FORBIDDEN_NODES):
            return False, "forbidden construct: " + type(node).__name__
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "dunder attribute access is forbidden"
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            return False, "forbidden name: " + node.id
    return True, "ok"

def _same(got, want):
    return type(got) is type(want) and got == want

def _run(payload):
    code = payload["code"]
    ok, reason = _validate(code)
    if not ok:
        return {"syntax_ok": False, "passed": 0, "total": len(payload["cases"]), "failures": [], "error": reason}
    builtins = dict(payload["builtins"])
    namespace = {"__builtins__": builtins, "__name__": "answer"}
    try:
        exec(compile(code, "<answer>", "exec"), namespace, namespace)
    except BaseException as exc:
        return {"syntax_ok": True, "passed": 0, "total": len(payload["cases"]), "failures": [], "error": "load failed: " + type(exc).__name__}
    fn = namespace.get(payload["function"])
    if not callable(fn):
        return {"syntax_ok": True, "passed": 0, "total": len(payload["cases"]), "failures": [], "error": "function missing"}
    passed = 0
    failures = []
    for index, case in enumerate(payload["cases"]):
        args = case["args"]
        expect_error = case.get("expect_error")
        try:
            got = fn(*args)
        except BaseException as exc:
            if expect_error and type(exc).__name__ == expect_error:
                passed += 1
            else:
                failures.append({"case": index, "error": type(exc).__name__})
            continue
        if expect_error:
            failures.append({"case": index, "error": "expected " + expect_error})
        elif _same(got, case.get("expect")):
            passed += 1
        else:
            failures.append({"case": index, "error": "wrong value"})
        if len(failures) >= 8:
            break
    return {"syntax_ok": True, "passed": passed, "total": len(payload["cases"]), "failures": failures, "error": None}

def main():
    _limits()
    import builtins as _builtins_module
    raw = sys.stdin.read(1048576)
    payload = json.loads(raw)
    payload["builtins"] = {name: getattr(_builtins_module, name) for name in payload["builtins"]}
    real_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        result = _run(payload)
    finally:
        sys.stdout = real_stdout
    sys.stdout.write(json.dumps(result, separators=(",", ":"))[:4096])

if __name__ == "__main__":
    main()
"""


_CONTAINMENT_STATUS: bool | None = None
_CONTAINMENT_PROBE = r"""
import json
import os
import resource
limits = {
    "cpu": resource.getrlimit(resource.RLIMIT_CPU),
    "as": resource.getrlimit(resource.RLIMIT_AS),
    "core": resource.getrlimit(resource.RLIMIT_CORE),
    "fsize": resource.getrlimit(resource.RLIMIT_FSIZE),
    "nofile": resource.getrlimit(resource.RLIMIT_NOFILE),
}
limits_ok = (
    limits["cpu"][0] <= 2
    and limits["as"][0] <= 256 * 1024 * 1024
    and limits["core"][0] == 0
    and limits["fsize"][0] == 0
    and limits["nofile"][0] <= 16
)
home_visible = os.path.exists("/home") or os.path.exists(os.path.expanduser("~"))
parent_netns = __PARENT_NETNS__
def netns_id():
    try:
        return os.readlink("/proc/self/ns/net")
    except OSError:
        try:
            return str(os.stat("/proc/self/ns/net").st_ino)
        except OSError:
            return None
child_netns = netns_id()
network_namespace_isolated = bool(parent_netns and child_netns and child_netns != parent_netns)
network_blocked = network_namespace_isolated
root_entries = sorted(os.listdir("/"))
print(json.dumps({
    "ok": bool(limits_ok and not home_visible and network_blocked),
    "limits_ok": limits_ok,
    "home_visible": home_visible,
    "network_blocked": network_blocked,
    "network_namespace_isolated": network_namespace_isolated,
    "root_entries": root_entries,
}, sort_keys=True))
"""


def _apply_process_limits():
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))


def _bwrap_argv(script: str) -> list[str] | None:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return None
    python_path = os.path.realpath(sys.executable)
    if not os.path.exists(python_path):
        return None
    argv = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--ro-bind", "/usr", "/usr",
        "--tmpfs", "/tmp",
        "--proc", "/proc",
        "--dev", "/dev",
        "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "PYTHONHASHSEED", "0",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "LC_ALL", "C.UTF-8",
        "--chdir", "/tmp",
        python_path,
        "-I",
        "-S",
        "-c",
        script,
    ]
    # Insert library binds before the python executable arguments.
    lib_binds = []
    for path in ("/lib", "/lib64"):
        if os.path.exists(path):
            lib_binds.extend(["--ro-bind", path, path])
    insert_at = argv.index("--clearenv")
    argv[insert_at:insert_at] = lib_binds
    return argv


def _containment_verified() -> bool:
    global _CONTAINMENT_STATUS
    if _CONTAINMENT_STATUS is not None:
        return _CONTAINMENT_STATUS
    try:
        parent_netns = os.readlink("/proc/self/ns/net")
    except OSError:
        try:
            parent_netns = str(os.stat("/proc/self/ns/net").st_ino)
        except OSError:
            _CONTAINMENT_STATUS = False
            return False
    script = _CONTAINMENT_PROBE.replace("__PARENT_NETNS__", json.dumps(parent_netns))
    argv = _bwrap_argv(script)
    if argv is None:
        _CONTAINMENT_STATUS = False
        return False
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={},
            text=True,
            preexec_fn=_apply_process_limits,
        )
        stdout, _stderr = proc.communicate(timeout=5)
    except (OSError, subprocess.SubprocessError):
        _CONTAINMENT_STATUS = False
        return False
    if proc.returncode != 0:
        _CONTAINMENT_STATUS = False
        return False
    try:
        payload = json.loads(stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        _CONTAINMENT_STATUS = False
        return False
    _CONTAINMENT_STATUS = bool(isinstance(payload, dict) and payload.get("ok") is True)
    return _CONTAINMENT_STATUS


def sandbox_availability() -> tuple[bool, str | None]:
    """Return whether verified bwrap isolation is available, with a skip reason if not."""
    if _containment_verified():
        return True, None
    if shutil.which("bwrap") is None:
        return False, "bwrap not installed"
    return False, "verified bwrap isolation not available"


def run_python_cases(code: str, function: str, cases, timeout: float = 3.0) -> dict:
    """Run one pure-Python answer against independent cases in a child interpreter."""
    ok, reason = validate_pure_python(code)
    if not ok:
        return {
            "syntax_ok": False,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": reason,
        }
    payload = {
        "code": code,
        "function": function,
        "cases": list(cases),
        "builtins": sorted(_ALLOWED_BUILTINS),
    }
    if not _containment_verified():
        return {
            "syntax_ok": False,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": "sandbox unavailable: verified bwrap isolation not available",
        }
    argv = _bwrap_argv(_CHILD_RUNNER)
    if argv is None:
        return {
            "syntax_ok": False,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": "sandbox unavailable: bwrap not found",
        }
    proc = None
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={},
            text=True,
            start_new_session=True,
            preexec_fn=_apply_process_limits,
        )
        stdout, stderr = proc.communicate(json.dumps(payload, separators=(",", ":")), timeout=timeout)
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.communicate()
        return {
            "syntax_ok": True,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": "timeout",
        }
    except OSError as exc:
        return {
            "syntax_ok": False,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": f"sandbox unavailable: {type(exc).__name__}",
        }
    if proc.returncode != 0:
        return {
            "syntax_ok": False,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": f"sandbox exit {proc.returncode}",
        }
    if len(stdout.encode("utf-8")) > MAX_OUTPUT_BYTES:
        return {
            "syntax_ok": False,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": "sandbox output too large",
        }
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return {
            "syntax_ok": False,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": "malformed sandbox output",
        }
    if not isinstance(result, dict):
        return {
            "syntax_ok": False,
            "passed": 0,
            "total": len(cases),
            "failures": [],
            "error": "malformed sandbox result",
        }
    result.setdefault("failures", [])
    result.setdefault("error", None)
    result["total"] = len(cases)
    return result


def strip_single_fence(text: str):
    """Return (code, format_ok). A single outer markdown fence is recorded, not hidden."""
    stripped = text.strip()
    if "```" not in text:
        return text, True
    match = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```\s*", stripped, re.DOTALL)
    if match:
        return match.group(1), False
    return text, False


def normalize_prose(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def evaluate_task(task: dict, text: str) -> dict:
    """Evaluate one model answer against the task's independent answer key."""
    if task["evaluator"] == "python_code":
        code, format_ok = strip_single_fence(text)
        result = run_python_cases(code, task["function"], task["cases"])
        error = result.get("error")
        sandbox_unavailable = isinstance(error, str) and error.startswith("sandbox unavailable")
        correct = None if sandbox_unavailable else bool(
            result.get("syntax_ok") and result.get("passed") == len(task["cases"]) and not error
        )
        return {
            "correct": correct,
            "evaluator": "python_code",
            "format_ok": format_ok,
            "tests_passed": result.get("passed", 0),
            "tests_total": len(task["cases"]),
            "failure_reason": error or (None if correct else "failed tests"),
            "failures": result.get("failures", [])[:4],
            "unverified": sandbox_unavailable,
        }
    if task["evaluator"] in ("prose_exact", "prompt_derived_key"):
        normalized = normalize_prose(text)
        accepted = {normalize_prose(item) for item in task["accepted"]}
        correct = normalized in accepted
        return {
            "correct": correct,
            "evaluator": task["evaluator"],
            "format_ok": correct,
            "tests_passed": 1 if correct else 0,
            "tests_total": 1,
            "failure_reason": None if correct else "not an accepted canonical answer",
            "failures": [],
        }
    raise ValueError(f"unsupported evaluator: {task['evaluator']}")


def _key_material(task: dict) -> dict:
    return {
        "id": task["id"],
        "evaluator": task["evaluator"],
        "function": task.get("function"),
        "reference_source": task.get("reference_source"),
        "cases": task.get("cases", []),
        "accepted": task.get("accepted", []),
    }


def answer_key_sha256(task: dict) -> str:
    return sha256_json(_key_material(task))


TASKS = [
    {
        "id": "coding_merge_spans",
        "schema_kind": "coding",
        "subkind": "coding",
        "evaluator": "python_code",
        "function": "merge_spans",
        "max_new_tokens": 512,
        "prompt": (
            "Implement a pure Python function merge_spans(spans) for integer intervals. "
            "spans is an iterable of two-element [start, end] lists representing half-open intervals. "
            "Ignore empty intervals where start == end. Raise ValueError when start > end. "
            "Merge overlapping or adjacent intervals. Return a sorted list of [start, end] lists. "
            "Do not mutate the input. Return only Python source without markdown."
        ),
        "reference_source": (
            "def merge_spans(spans):\n"
            "    items = []\n"
            "    for span in spans:\n"
            "        start, end = span\n"
            "        if start > end:\n"
            "            raise ValueError('reversed span')\n"
            "        if start == end:\n"
            "            continue\n"
            "        items.append((start, end))\n"
            "    items.sort()\n"
            "    merged = []\n"
            "    for start, end in items:\n"
            "        if merged and start <= merged[-1][1]:\n"
            "            if end > merged[-1][1]:\n"
            "                merged[-1] = [merged[-1][0], end]\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return merged\n"
        ),
        "cases": [
            {"args": [[]], "expect": []},
            {"args": [[[1, 2], [2, 3]]], "expect": [[1, 3]]},
            {"args": [[[5, 7], [1, 3], [2, 4]]], "expect": [[1, 4], [5, 7]]},
            {"args": [[[1, 1], [2, 3]]], "expect": [[2, 3]]},
            {"args": [[[3, 1]]], "expect_error": "ValueError"},
            {"args": [[[-2, 0], [0, 2]]], "expect": [[-2, 2]]},
        ],
    },
    {
        "id": "coding_rle",
        "schema_kind": "coding",
        "subkind": "coding",
        "evaluator": "python_code",
        "function": "rle",
        "max_new_tokens": 512,
        "prompt": (
            "Implement a pure Python function rle(text) that run-length encodes a string. "
            "Return a list of [character, count] pairs for each maximal run of equal characters, in order. "
            "Return [] for an empty string. Return only Python source without markdown."
        ),
        "reference_source": (
            "def rle(text):\n"
            "    out = []\n"
            "    for ch in text:\n"
            "        if out and out[-1][0] == ch:\n"
            "            out[-1][1] += 1\n"
            "        else:\n"
            "            out.append([ch, 1])\n"
            "    return out\n"
        ),
        "cases": [
            {"args": [""], "expect": []},
            {"args": ["aaabbc"], "expect": [["a", 3], ["b", 2], ["c", 1]]},
            {"args": ["a"], "expect": [["a", 1]]},
            {"args": ["abba"], "expect": [["a", 1], ["b", 2], ["a", 1]]},
            {"args": ["  x"], "expect": [[" ", 2], ["x", 1]]},
        ],
    },
    {
        "id": "coding_grid_paths",
        "schema_kind": "coding",
        "subkind": "coding",
        "evaluator": "python_code",
        "function": "count_paths",
        "max_new_tokens": 512,
        "prompt": (
            "Implement a pure Python function count_paths(rows, cols, blocked) counting monotone lattice paths "
            "from (0, 0) to (rows - 1, cols - 1) moving only right or down. blocked is a list of [row, col] "
            "blocked cells. Raise ValueError if rows < 1 or cols < 1. Return 0 if the start or end cell is blocked. "
            "Return the exact integer count. Return only Python source without markdown."
        ),
        "reference_source": (
            "def count_paths(rows, cols, blocked):\n"
            "    if rows < 1 or cols < 1:\n"
            "        raise ValueError('dimensions must be positive')\n"
            "    blocked_set = set()\n"
            "    for cell in blocked:\n"
            "        blocked_set.add((cell[0], cell[1]))\n"
            "    if (0, 0) in blocked_set or (rows - 1, cols - 1) in blocked_set:\n"
            "        return 0\n"
            "    dp = [0] * cols\n"
            "    dp[0] = 1\n"
            "    for r in range(rows):\n"
            "        for c in range(cols):\n"
            "            if (r, c) in blocked_set:\n"
            "                dp[c] = 0\n"
            "            elif c > 0:\n"
            "                dp[c] += dp[c - 1]\n"
            "    return dp[cols - 1]\n"
        ),
        "cases": [
            {"args": [2, 2, []], "expect": 2},
            {"args": [3, 3, []], "expect": 6},
            {"args": [3, 3, [[1, 1]]], "expect": 2},
            {"args": [1, 1, []], "expect": 1},
            {"args": [1, 1, [[0, 0]]], "expect": 0},
            {"args": [2, 3, [[0, 1], [1, 0]]], "expect": 0},
            {"args": [0, 2, []], "expect_error": "ValueError"},
            {"args": [3, 3, [[0, 0]]], "expect": 0},
        ],
    },
    {
        "id": "unfamiliar_roman",
        "schema_kind": "coding",
        "subkind": "unfamiliar_code",
        "evaluator": "python_code",
        "function": "roman_to_int",
        "max_new_tokens": 512,
        "prompt": (
            "Implement a pure Python function roman_to_int(text) that converts a valid uppercase Roman numeral "
            "in the standard subtractive form (1 to 3999) to an integer. Raise ValueError for empty text or "
            "invalid characters, non-canonical repetition, or out-of-range values. Return only Python source without markdown."
        ),
        "reference_source": (
            "def roman_to_int(text):\n"
            "    if not isinstance(text, str) or not text:\n"
            "        raise ValueError('empty')\n"
            "    values = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n"
            "    total = 0\n"
            "    prev = 0\n"
            "    for ch in reversed(text):\n"
            "        if ch not in values:\n"
            "            raise ValueError('bad character')\n"
            "        val = values[ch]\n"
            "        if val < prev:\n"
            "            total -= val\n"
            "        else:\n"
            "            total += val\n"
            "            prev = val\n"
            "    if not 1 <= total <= 3999:\n"
            "        raise ValueError('range')\n"
            "    table = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), "
            "(50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]\n"
            "    out = []\n"
            "    n = total\n"
            "    for value, symbol in table:\n"
            "        while n >= value:\n"
            "            out.append(symbol)\n"
            "            n -= value\n"
            "    if ''.join(out) != text:\n"
            "        raise ValueError('not canonical')\n"
            "    return total\n"
        ),
        "cases": [
            {"args": ["MCMXCIV"], "expect": 1994},
            {"args": ["IX"], "expect": 9},
            {"args": ["LVIII"], "expect": 58},
            {"args": ["MMMCMXCIX"], "expect": 3999},
            {"args": ["I"], "expect": 1},
            {"args": ["IIII"], "expect_error": "ValueError"},
            {"args": ["VX"], "expect_error": "ValueError"},
            {"args": ["IC"], "expect_error": "ValueError"},
            {"args": [""], "expect_error": "ValueError"},
            {"args": ["ABC"], "expect_error": "ValueError"},
            {"args": ["iv"], "expect_error": "ValueError"},
        ],
    },
    {
        "id": "unfamiliar_crc8",
        "schema_kind": "coding",
        "subkind": "unfamiliar_code",
        "evaluator": "python_code",
        "function": "crc8",
        "max_new_tokens": 512,
        "prompt": (
            "Implement a pure Python function crc8(data) that computes CRC-8/SMBUS over data (bytes, bytearray, "
            "or list of integers 0..255): polynomial 0x07, initial value 0x00, no input or output reflection, "
            "no final XOR. Return the integer checksum. Return only Python source without markdown."
        ),
        "reference_source": (
            "def crc8(data):\n"
            "    crc = 0\n"
            "    for byte in data:\n"
            "        if not isinstance(byte, int) or byte < 0 or byte > 255:\n"
            "            raise ValueError('byte out of range')\n"
            "        crc ^= byte\n"
            "        for _ in range(8):\n"
            "            if crc & 0x80:\n"
            "                crc = ((crc << 1) ^ 0x07) & 0xFF\n"
            "            else:\n"
            "                crc = (crc << 1) & 0xFF\n"
            "    return crc\n"
        ),
        "cases": [
            {"args": [[]], "expect": 0},
            {"args": [[49, 50, 51, 52, 53, 54, 55, 56, 57]], "expect": 244},
            {"args": [[0]], "expect": 0},
            {"args": [[104, 101, 108, 108, 111]], "expect": 146},
            {"args": [[0, 1, 2, 3, 255]], "expect": 12},
        ],
    },
    {
        "id": "unfamiliar_rpn",
        "schema_kind": "coding",
        "subkind": "unfamiliar_code",
        "evaluator": "python_code",
        "function": "eval_rpn",
        "max_new_tokens": 512,
        "prompt": (
            "Implement a pure Python function eval_rpn(tokens) that evaluates an integer Reverse Polish Notation "
            "expression. tokens is a list of strings. Valid operators are '+', '-', '*', and '/' (floor division). "
            "Raise ValueError for an unknown token, non-integer operand, division by zero, or an expression that "
            "does not reduce to exactly one value. Return only Python source without markdown."
        ),
        "reference_source": (
            "def eval_rpn(tokens):\n"
            "    stack = []\n"
            "    for token in tokens:\n"
            "        if token in ('+', '-', '*', '/'):\n"
            "            if len(stack) < 2:\n"
            "                raise ValueError('missing operand')\n"
            "            right = stack.pop()\n"
            "            left = stack.pop()\n"
            "            if token == '+':\n"
            "                stack.append(left + right)\n"
            "            elif token == '-':\n"
            "                stack.append(left - right)\n"
            "            elif token == '*':\n"
            "                stack.append(left * right)\n"
            "            else:\n"
            "                if right == 0:\n"
            "                    raise ValueError('division by zero')\n"
            "                stack.append(left // right)\n"
            "        else:\n"
            "            body = token[1:] if token.startswith('-') else token\n"
            "            if not body.isdigit() or token in ('', '-'):\n"
            "                raise ValueError('bad operand')\n"
            "            stack.append(int(token))\n"
            "    if len(stack) != 1:\n"
            "        raise ValueError('bad expression')\n"
            "    return stack[0]\n"
        ),
        "cases": [
            {"args": [["2", "3", "+"]], "expect": 5},
            {"args": [["5", "1", "2", "+", "4", "*", "+", "3", "-"]], "expect": 14},
            {"args": [["7", "2", "/"]], "expect": 3},
            {"args": [["-3", "2", "*"]], "expect": -6},
            {"args": [["3", "4", "-"]], "expect": -1},
            {"args": [["2", "0", "/"]], "expect_error": "ValueError"},
            {"args": [["1", "+"]], "expect_error": "ValueError"},
            {"args": [["1", "2"]], "expect_error": "ValueError"},
            {"args": [["a", "2", "+"]], "expect_error": "ValueError"},
        ],
    },
    {
        "id": "edit_binary_search",
        "schema_kind": "edits",
        "subkind": "edits",
        "evaluator": "python_code",
        "function": "find_index",
        "max_new_tokens": 256,
        "prompt": (
            "Fix the bug in this Python function so it returns the index of target in sorted values, or -1 when absent. "
            "Keep the function name and signature. Return only the corrected Python source without markdown.\n\n"
            "def find_index(values, target):\n"
            "    lo = 0\n"
            "    hi = len(values) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if values[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return lo if lo < len(values) and values[lo] == target else -1\n"
        ),
        "reference_source": (
            "def find_index(values, target):\n"
            "    lo = 0\n"
            "    hi = len(values) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if values[mid] < target:\n"
            "            lo = mid + 1\n"
            "        elif values[mid] > target:\n"
            "            hi = mid - 1\n"
            "        else:\n"
            "            return mid\n"
            "    return -1\n"
        ),
        "cases": [
            {"args": [[1, 3, 5, 7], 5], "expect": 2},
            {"args": [[], 1], "expect": -1},
            {"args": [[2], 2], "expect": 0},
            {"args": [[2], 3], "expect": -1},
            {"args": [[1, 2, 3, 4], 1], "expect": 0},
            {"args": [[1, 2, 3, 4], 4], "expect": 3},
            {"args": [[1, 2, 3, 4], 9], "expect": -1},
            {"args": [[1, 2, 2, 3], 2], "expect": 1},
        ],
    },
    {
        "id": "edit_merge_sorted",
        "schema_kind": "edits",
        "subkind": "edits",
        "evaluator": "python_code",
        "function": "merge_sorted",
        "max_new_tokens": 256,
        "prompt": (
            "Fix the bug in this Python function so it returns a new sorted list containing all elements of sorted "
            "lists a and b. Keep the function name and signature. Return only the corrected Python source without markdown.\n\n"
            "def merge_sorted(a, b):\n"
            "    out = []\n"
            "    i = 0\n"
            "    j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n"
            "            out.append(a[i])\n"
            "            i += 1\n"
            "        else:\n"
            "            out.append(b[j])\n"
            "            j += 1\n"
            "    return out\n"
        ),
        "reference_source": (
            "def merge_sorted(a, b):\n"
            "    out = []\n"
            "    i = 0\n"
            "    j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n"
            "            out.append(a[i])\n"
            "            i += 1\n"
            "        else:\n"
            "            out.append(b[j])\n"
            "            j += 1\n"
            "    out.extend(a[i:])\n"
            "    out.extend(b[j:])\n"
            "    return out\n"
        ),
        "cases": [
            {"args": [[], []], "expect": []},
            {"args": [[1, 3], [2, 4]], "expect": [1, 2, 3, 4]},
            {"args": [[1, 2], []], "expect": [1, 2]},
            {"args": [[], [3]], "expect": [3]},
            {"args": [[1, 1, 2], [1, 2]], "expect": [1, 1, 1, 2, 2]},
            {"args": [[5], [1, 2, 3]], "expect": [1, 2, 3, 5]},
        ],
    },
    {
        "id": "edit_clamp",
        "schema_kind": "edits",
        "subkind": "edits",
        "evaluator": "python_code",
        "function": "clamp",
        "max_new_tokens": 256,
        "prompt": (
            "Fix the bug in this Python function so it clamps x to the inclusive range [lo, hi], and raises "
            "ValueError when lo > hi. Keep the function name and signature. Return only the corrected Python source without markdown.\n\n"
            "def clamp(x, lo, hi):\n"
            "    if lo > hi:\n"
            "        return x\n"
            "    if x < lo:\n"
            "        return lo\n"
            "    if x > hi:\n"
            "        return hi\n"
            "    return x\n"
        ),
        "reference_source": (
            "def clamp(x, lo, hi):\n"
            "    if lo > hi:\n"
            "        raise ValueError('empty range')\n"
            "    if x < lo:\n"
            "        return lo\n"
            "    if x > hi:\n"
            "        return hi\n"
            "    return x\n"
        ),
        "cases": [
            {"args": [5, 0, 10], "expect": 5},
            {"args": [-1, 0, 10], "expect": 0},
            {"args": [11, 0, 10], "expect": 10},
            {"args": [0, 0, 10], "expect": 0},
            {"args": [10, 0, 10], "expect": 10},
            {"args": [1, 5, 2], "expect_error": "ValueError"},
        ],
    },
    {
        "id": "prose_active",
        "schema_kind": "prose",
        "subkind": "prose",
        "evaluator": "prose_exact",
        "max_new_tokens": 128,
        "prompt": (
            "Rewrite this sentence in the active voice without changing the tense or replacing any nouns. "
            "Use a single sentence, with no quotes or explanation. Sentence: The report was reviewed by the auditor."
        ),
        "accepted": ["The auditor reviewed the report."],
    },
    {
        "id": "prose_tense",
        "schema_kind": "prose",
        "subkind": "prose",
        "evaluator": "prose_exact",
        "max_new_tokens": 128,
        "prompt": (
            "Change this sentence to the past tense without adding or removing facts. "
            "Use a single sentence, with no quotes or explanation. Sentence: The courier delivers the parcel."
        ),
        "accepted": ["The courier delivered the parcel."],
    },
    {
        "id": "prose_compact",
        "schema_kind": "prose",
        "subkind": "prose",
        "evaluator": "prose_exact",
        "max_new_tokens": 128,
        "prompt": (
            "Remove redundant words so this sentence is exactly six words long and keeps every fact. "
            "Use a single sentence, with no quotes or explanation. Sentence: The bright red alarm bell rang loudly."
        ),
        "accepted": ["The red alarm bell rang loudly."],
    },
]


TASK_BY_ID = {task["id"]: task for task in TASKS}


def self_test_answer_keys() -> dict:
    """Prove every key passes its reference and rejects a deliberate mutation."""
    available, reason = sandbox_availability()
    if not available:
        return {
            "available": False,
            "skipped": True,
            "status": "unavailable",
            "reason": reason,
            "tasks": len(TASKS),
            "passed": 0,
            "rows": [],
        }
    rows = []
    for task in TASKS:
        if task["evaluator"] == "python_code":
            good = evaluate_task(task, task["reference_source"])
            mutated = f"def {task['function']}(*args, **kwargs):\n    return None\n"
            bad = evaluate_task(task, mutated)
            ok = bool(good["correct"] and not bad["correct"])
            rows.append({"id": task["id"], "reference_passed": good["correct"], "mutation_rejected": not bad["correct"], "ok": ok})
        else:
            good = evaluate_task(task, task["accepted"][0])
            bad = evaluate_task(task, task["accepted"][0] + " Extra words.")
            ok = bool(good["correct"] and not bad["correct"])
            rows.append({"id": task["id"], "reference_passed": good["correct"], "mutation_rejected": not bad["correct"], "ok": ok})
    passed = sum(1 for row in rows if row["ok"])
    return {
        "available": True,
        "skipped": False,
        "status": "passed" if passed == len(rows) else "failed",
        "reason": None,
        "tasks": len(rows),
        "passed": passed,
        "rows": rows,
    }
