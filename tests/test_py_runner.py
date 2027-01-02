"""Tests for OS confinement and the Python 3.13 execution harness (`seed42.py_runner`)."""

from __future__ import annotations

import json
import math
import pkgutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from seed42 import confinement
from seed42.py_runner import (
    PrefixView,
    ProgramRunError,
    RunConfig,
    RunErrorKind,
    compute_speed_bits,
    run_python_program,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOUTH_POLE_TARGET = REPO_ROOT / "targets" / "empirical" / "south-pole-co2-1984-2025.v1.json"

CHAIT_SOUTH_POLE = """
def predict(earlier):
    if len(earlier) > 12:
        return earlier[-1] + earlier[-12] - earlier[-13]
    if earlier:
        return earlier[-1]
    return 342
"""


@pytest.fixture
def linux_confined() -> None:
    try:
        confinement.check_available()
    except confinement.ConfinementError as exc:
        pytest.skip(str(exc))


# ----------------------------------------- PrefixView
def test_prefix_view_indexing_slicing_truthiness_and_immutability() -> None:
    backing: list[float] = [10.0, 20.0, 30.0, 40.0]
    empty: PrefixView[float] = PrefixView(backing, 0)
    assert len(empty) == 0
    assert not empty
    assert empty[:] == ()
    with pytest.raises(IndexError):
        _ = empty[0]

    view: PrefixView[float] = PrefixView(backing, 3)
    assert len(view) == 3
    assert bool(view) is True
    assert view[0] == 10.0
    assert view[-1] == 30.0
    assert view[-3] == 10.0
    assert view[1:3] == (20.0, 30.0)
    assert isinstance(view[1:3], tuple)
    assert view[::-1] == (30.0, 20.0, 10.0)
    assert list(view) == [10.0, 20.0, 30.0]
    assert list(reversed(view)) == [30.0, 20.0, 10.0]

    # Backing growth must not expand an existing PrefixView beyond its cursor.
    backing.append(50.0)
    assert len(view) == 3
    with pytest.raises(IndexError):
        _ = view[3]
    with pytest.raises(IndexError):
        _ = view[-4]

    # Immutable view: no item assignment or attribute mutation.
    with pytest.raises(TypeError):
        view[0] = 99.0  # type: ignore[index]
    with pytest.raises(AttributeError):
        view._limit = 4  # type: ignore[misc]

    # If numpy is installed, verify np.asarray compatibility.
    np_mod = pytest.importorskip("numpy") if "numpy" in sys.modules else None
    if np_mod is not None:
        arr = np_mod.asarray(view)
        assert arr.shape == (3,)
        assert arr.tolist() == [10.0, 20.0, 30.0]


# ----------------------------------------- Batch & Sequential Contracts
@pytest.mark.usefixtures("linux_confined")
def test_batch_generate_1d_and_2d_with_quantization_and_coarse_quantum() -> None:
    src_1d = """
def generate(n):
    return [-0.0, 845.0, 855.0, 852.0][:n]
"""
    res_even = run_python_program(
        src_1d,
        mode="batch",
        entrypoint_name="generate",
        arity=1,
        n=4,
        exponents=(0, 0, 0, 0),
        rounding="half_even",
        quantum=(10, 0),
    )
    assert res_even.confined is True
    assert res_even.predictions == (0.0, 845.0, 855.0, 852.0)
    assert math.copysign(1.0, res_even.predictions[0]) == 1.0
    # Preserves display exponent 0 ("840", never "8.4E+2") with ties-to-even at q=10.
    assert res_even.quantized_predictions == ("0", "840", "860", "850")
    assert res_even.speed_bits == 0

    res_up = run_python_program(
        src_1d,
        mode="batch",
        entrypoint_name="generate",
        arity=1,
        n=4,
        exponents=(0, 0, 0, 0),
        rounding="half_up",
        quantum=(10, 0),
    )
    assert res_up.quantized_predictions == ("0", "850", "860", "850")

    src_2d = """
def generate(n, shape):
    rows, cols = shape
    return [[float(r * cols + c) for c in range(cols)] for r in range(rows)]
"""
    res_2d = run_python_program(
        src_2d,
        mode="batch",
        entrypoint_name="generate",
        arity=2,
        n=6,
        shape=(2, 3),
        exponents=(-1,) * 6,
    )
    assert res_2d.predictions == (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    assert res_2d.quantized_predictions == ("0.0", "1.0", "2.0", "3.0", "4.0", "5.0")


@pytest.mark.usefixtures("linux_confined")
@pytest.mark.parametrize(
    "source",
    [
        "def generate(n):\n    return [True] * n\n",
        "def generate(n):\n    return [float('nan')] * n\n",
        "def generate(n):\n    return [float('inf')] * n\n",
        "def generate(n):\n    return [1.0, 2.0]\n",
        "def generate(n):\n    return [1 + 2j] * n\n",
        "def generate(n):\n    return '123'\n",
    ],
)
def test_batch_rejects_bad_returns(source: str) -> None:
    with pytest.raises(ProgramRunError) as exc_info:
        run_python_program(source, mode="batch", entrypoint_name="generate", arity=1, n=3)
    assert exc_info.value.kind is RunErrorKind.BAD_RETURN


@pytest.mark.usefixtures("linux_confined")
def test_sequential_chait_south_pole_zero_speed_bits() -> None:
    target = json.loads(SOUTH_POLE_TARGET.read_text(encoding="utf-8"))
    texts: list[str] = target["values"]
    n = len(texts)
    assert n == 504
    observed = tuple(float(t) for t in texts)
    exponents = (-2,) * n

    res = run_python_program(
        CHAIT_SOUTH_POLE,
        mode="sequential",
        entrypoint_name="predict",
        arity=1,
        n=n,
        observed_values=observed,
        exponents=exponents,
        rounding="half_even",
        config=RunConfig(check_determinism=True),
    )
    assert res.confined is True
    assert len(res.predictions) == n
    assert res.quantized_predictions is not None
    assert res.quantized_predictions[0] == "342.00"
    assert res.quantized_predictions[1] == texts[0]
    exact_matches = sum(
        Decimal(q) == Decimal(t) for q, t in zip(res.quantized_predictions, texts, strict=True)
    )
    assert exact_matches == 13
    assert res.py_steps > 0
    assert res.c_work == 0
    assert res.work_units == res.py_steps
    assert res.speed_bits == 0

    # Alpha-renamed erased entrypoint name (e.g. `_p_0` emitted by py_scorer) works identically.
    erased = CHAIT_SOUTH_POLE.replace("def predict(earlier):", "def _p_0(_v_0):").replace(
        "earlier", "_v_0"
    )
    erased_res = run_python_program(
        erased,
        mode="sequential",
        entrypoint_name="_p_0",
        arity=1,
        n=n,
        observed_values=observed,
        exponents=exponents,
        rounding="half_even",
    )
    assert erased_res.predictions == res.predictions
    assert erased_res.quantized_predictions == res.quantized_predictions
    assert erased_res.work_units == res.work_units


@pytest.mark.usefixtures("linux_confined")
def test_sequential_withheld_gaps_and_observed_flag_without_leakage() -> None:
    # A model taking (earlier, observed) sees True on visible steps and False on gaps.
    # At gaps, earlier holds the model's own quantized prediction, never withheld truth.
    src = """
def predict(earlier, observed):
    if not earlier:
        return 10.0
    if observed[-1]:
        return earlier[-1] + 1.0
    return earlier[-1] + 0.5
"""
    obs_with_gaps: tuple[float | None, ...] = (10.0, 20.0, None, None, 100.0, None)
    res = run_python_program(
        src,
        mode="sequential",
        entrypoint_name="predict",
        arity=2,
        n=6,
        observed_values=obs_with_gaps,
        exponents=(-1,) * 6,
    )
    # Step 0: empty -> 10.0; observed[0]=10.0 (True)
    # Step 1: earlier=[10.0], obs=[True] -> 11.0; observed[1]=20.0 (True)
    # Step 2: earlier=[10, 20], obs=[T, T] -> 21.0; gap -> append own 21.0 (False)
    # Step 3: earlier=[..., 21.0], obs=[T, T, F] -> 21.5; gap -> append own 21.5 (False)
    # Step 4: earlier=[..., 21.5], obs=[T, T, F, F] -> 22.0; observed[4]=100.0 (True)
    # Step 5: earlier=[..., 100.0], obs=[..., T] -> 101.0
    assert res.predictions == (10.0, 11.0, 21.0, 21.5, 22.0, 101.0)
    assert res.quantized_predictions == ("10.0", "11.0", "21.0", "21.5", "22.0", "101.0")


@pytest.mark.usefixtures("linux_confined")
def test_open_loop_exact_equivalence_and_zero_observation_access() -> None:
    # Exact recurrence matching ground truth on every step: open-loop and teacher-forced
    # runs must produce bit-identical predictions, quantized strings, and work counts.
    recurrence = """
def predict(earlier):
    if not earlier:
        return 1.25
    return earlier[-1] * 1.1 + 0.25
"""
    n = 20
    exponents = (-2,) * n
    open_res = run_python_program(
        recurrence,
        mode="sequential",
        entrypoint_name="predict",
        arity=1,
        n=n,
        observed_values=None,
        exponents=exponents,
        config=RunConfig(open_loop=True),
    )
    assert open_res.quantized_predictions is not None
    ground_truth = tuple(float(s) for s in open_res.quantized_predictions)

    teacher_res = run_python_program(
        recurrence,
        mode="sequential",
        entrypoint_name="predict",
        arity=1,
        n=n,
        observed_values=ground_truth,
        exponents=exponents,
        config=RunConfig(open_loop=False),
    )
    assert teacher_res.predictions == open_res.predictions
    assert teacher_res.quantized_predictions == open_res.quantized_predictions
    assert teacher_res.work_units == open_res.work_units

    # Passing completely unrelated observed_values with open_loop=True must have zero effect,
    # proving open-loop mode never sends observations to the worker.
    corrupted = (9999.0,) * n
    open_with_ignored_obs = run_python_program(
        recurrence,
        mode="sequential",
        entrypoint_name="predict",
        arity=1,
        n=n,
        observed_values=corrupted,
        exponents=exponents,
        config=RunConfig(open_loop=True),
    )
    assert open_with_ignored_obs.predictions == open_res.predictions
    assert open_with_ignored_obs.quantized_predictions == open_res.quantized_predictions


# ----------------------------------------- OS Confinement & Blocked Imports
@pytest.mark.usefixtures("linux_confined")
@pytest.mark.parametrize(
    ("source", "expected_kind"),
    [
        ("def generate(n):\n    open('/etc/passwd').read()\n    return [0.0] * n\n", RunErrorKind.RUNTIME),
        ("import os\ndef generate(n):\n    os.listdir('/')\n    return [0.0] * n\n", RunErrorKind.IMPORT_BLOCKED),
        ("import socket\ndef generate(n):\n    socket.socket()\n    return [0.0] * n\n", RunErrorKind.IMPORT_BLOCKED),
        ("import subprocess\ndef generate(n):\n    subprocess.run(['/bin/true'])\n    return [0.0] * n\n", RunErrorKind.IMPORT_BLOCKED),
        ("from pathlib import os\ndef generate(n):\n    return [0.0] * n\n", RunErrorKind.IMPORT_BLOCKED),
        ("def generate(n):\n    len.__self__.eval(\"__import__('os').listdir('/')\")\n    return [0.0] * n\n", RunErrorKind.IMPORT_BLOCKED),
        ("def generate(n):\n    len.__self__.eval(\"open('/etc/passwd').read()\")\n    return [0.0] * n\n", RunErrorKind.RUNTIME),
        ("def generate(n):\n    __import__('os').listdir('/')\n    return [0.0] * n\n", RunErrorKind.IMPORT_BLOCKED),
        ("import zlib\ndef generate(n):\n    return [0.0] * n\n", RunErrorKind.IMPORT_BLOCKED),
        ("import scipy.datasets\ndef generate(n):\n    return [0.0] * n\n", RunErrorKind.IMPORT_BLOCKED),
        (
            "def generate(n):\n"
            "    for c in object.__subclasses__():\n"
            "        if c.__name__ == '_IOBase':\n"
            "            for s in c.__subclasses__():\n"
            "                for s2 in s.__subclasses__():\n"
            "                    if s2.__name__ == 'FileIO':\n"
            "                        s2('/etc/passwd')\n"
            "    return [0.0] * n\n",
            RunErrorKind.CONFINEMENT,
        ),
        ("import typing\ndef generate(n):\n    return [float(len(typing.sys.modules))] * n\n", RunErrorKind.RUNTIME),
        (
            "def generate(n):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except ZeroDivisionError as exc:\n"
            "        tb = getattr(exc, '__trace' + 'back__')\n"
            "        f = getattr(tb, 'tb_' + 'frame')\n"
            "        while f is not None:\n"
            "            loc = getattr(f, 'f_' + 'locals')\n"
            "            if 'tracker' in loc:\n"
            "                loc['tracker'].py_steps = 1\n"
            "            f = getattr(f, 'f_' + 'back')\n"
            "    return [0.0] * n\n",
            RunErrorKind.CONFINEMENT,
        ),
        (
            "def generate(n):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except ZeroDivisionError as exc:\n"
            "        tb = getattr(exc, '__trace' + 'back__')\n"
            "        f = getattr(tb, 'tb_' + 'frame')\n"
            "        while f is not None:\n"
            "            loc = getattr(f, 'f_' + 'locals')\n"
            "            g = getattr(f, 'f_' + 'globals')\n"
            "            if 'writer' in loc and '_write_frame' in g:\n"
            "                g['_write_frame'](loc['writer'], {'ok': True, 'predictions': [99.0]*n, 'py_steps': 1, 'c_work': 0})\n"
            "            f = getattr(f, 'f_' + 'back')\n"
            "    return [0.0] * n\n",
            RunErrorKind.CONFINEMENT,
        ),
        (
            "import operator\n"
            "def generate(n):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except ZeroDivisionError as exc:\n"
            "        operator.attrgetter('__trace' + 'back__.tb_' + 'frame')(exc)\n"
            "    return [0.0] * n\n",
            RunErrorKind.CONFINEMENT,
        ),
        (
            "def generate(n):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except ZeroDivisionError as exc:\n"
            "        object.__getattribute__(exc, '__trace' + 'back__')\n"
            "    return [0.0] * n\n",
            RunErrorKind.CONFINEMENT,
        ),
        (
            "def generate(n):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except ZeroDivisionError as exc:\n"
            "        try:\n"
            "            getattr(exc, '__trace' + 'back__')\n"
            "        except BaseException:\n"
            "            pass\n"
            "    return [0.0] * n\n",
            RunErrorKind.CONFINEMENT,
        ),
        (
            "def generate(n):\n"
            "    getattr(object, '__sub' + 'classes__')()\n"
            "    return [0.0] * n\n",
            RunErrorKind.CONFINEMENT,
        ),
        (
            "def generate(n):\n"
            "    try:\n"
            "        getattr(generate, '__glo' + 'bals__')\n"
            "    except BaseException:\n"
            "        pass\n"
            "    return [0.0] * n\n",
            RunErrorKind.CONFINEMENT,
        ),
    ],
)
def test_confinement_blocks_escape_and_disallowed_imports(
    source: str, expected_kind: RunErrorKind
) -> None:
    with pytest.raises(ProgramRunError) as exc_info:
        run_python_program(source, mode="batch", entrypoint_name="generate", arity=1, n=3)
    assert exc_info.value.kind is expected_kind


@pytest.mark.usefixtures("linux_confined")
def test_sequential_blocks_future_observation_peeking() -> None:
    """Future observations stay in parent memory; frame/traceback peeks fail with CONFINEMENT."""
    peeks = (
        "def predict(earlier):\n"
        "    try:\n"
        "        1 / 0\n"
        "    except ZeroDivisionError as exc:\n"
        "        tb = getattr(exc, '__trace' + 'back__')\n"
        "        f = getattr(tb, 'tb_' + 'frame')\n"
        "        while f is not None:\n"
        "            loc = getattr(f, 'f_' + 'locals')\n"
        "            if 'observed_values' in loc:\n"
        "                return float(loc['observed_values'][len(earlier)])\n"
        "            f = getattr(f, 'f_' + 'back')\n"
        "    return 0.0\n",
        "def predict(earlier):\n"
        "    try:\n"
        "        1 / 0\n"
        "    except ZeroDivisionError as exc:\n"
        "        f = exc.__traceback__.tb_frame.f_back\n"
        "        return float(f.f_locals.get('n', 0))\n"
        "    return 0.0\n",
    )
    for src in peeks:
        with pytest.raises(ProgramRunError) as exc_info:
            run_python_program(
                src,
                mode="sequential",
                entrypoint_name="predict",
                arity=1,
                n=5,
                observed_values=(11.0, 22.0, 33.0, 44.0, 55.0),
            )
        assert exc_info.value.kind is RunErrorKind.CONFINEMENT


@pytest.mark.usefixtures("linux_confined")
def test_kernel_confinement_blocks_syscalls_even_with_prebound_references() -> None:
    """Verify OS confinement directly when a child already holds live os/_socket/subprocess refs."""
    probe = """
import json, os, _socket, subprocess, sys
from seed42 import confinement

confinement.confine_worker(cpu_seconds=5)

def blocked(fn):
    try:
        fn()
        return False
    except OSError:
        return True

results = {
    "open_passwd": blocked(lambda: os.open("/etc/passwd", os.O_RDONLY)),
    "listdir_root": blocked(lambda: os.listdir("/")),
    "unix_socket": blocked(lambda: _socket.socket(_socket.AF_UNIX)),
    "inet_socket": blocked(lambda: _socket.socket(_socket.AF_INET)),
    "pipe": blocked(os.pipe),
    "fork": blocked(os.fork),
    "subprocess": blocked(lambda: subprocess.Popen(["/bin/true"])),
}
print(json.dumps(results))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    outcomes = json.loads(proc.stdout)
    assert outcomes == {
        "open_passwd": True,
        "listdir_root": True,
        "unix_socket": True,
        "inet_socket": True,
        "pipe": True,
        "fork": True,
        "subprocess": True,
    }


def test_unavailable_confinement_fails_before_running_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confinement, "landlock_abi", lambda: 0)
    with pytest.raises(ProgramRunError) as exc_info:
        run_python_program(
            "def generate(n):\n    return [1.0] * n\n",
            mode="batch",
            entrypoint_name="generate",
            arity=1,
            n=4,
            config=RunConfig(confine=True),
        )
    assert exc_info.value.kind is RunErrorKind.CONFINEMENT


# ----------------------------------------- Deterministic Work Units, Levin Speed Bits & Caps
def test_compute_speed_bits_matches_spec() -> None:
    assert compute_speed_bits(0, 504) == 0
    assert compute_speed_bits(2_520, 504) == 0  # 5.0 ops/obs <= 64
    assert compute_speed_bits(64 * 504, 504) == 0  # exact free-tier edge
    assert compute_speed_bits(64 * 504 + 1, 504) == 1
    assert compute_speed_bits(128 * 504, 504) == 1
    assert compute_speed_bits(200_000, 504) == 3


@pytest.mark.usefixtures("linux_confined")
def test_work_units_speed_bits_and_hard_caps() -> None:
    fast_src = """
def generate(n):
    return [float(i) for i in range(n)]
"""
    fast_a = run_python_program(fast_src, mode="batch", entrypoint_name="generate", arity=1, n=50)
    fast_b = run_python_program(fast_src, mode="batch", entrypoint_name="generate", arity=1, n=50)
    assert fast_a.speed_bits == 0
    assert fast_a.work_units == fast_b.work_units
    assert fast_a.py_steps == fast_b.py_steps

    # Heavy loop exceeds free tier (64 * 10 = 640 work units) -> positive speed_bits.
    heavy_src = """
def generate(n):
    acc = 0
    for i in range(5000):
        acc += i & 1
    return [float(acc)] * n
"""
    heavy_a = run_python_program(heavy_src, mode="batch", entrypoint_name="generate", arity=1, n=10)
    heavy_b = run_python_program(heavy_src, mode="batch", entrypoint_name="generate", arity=1, n=10)
    assert heavy_a.work_units == heavy_b.work_units
    assert heavy_a.work_units > 5000
    assert heavy_a.speed_bits >= 3

    # Infinite loop (even wrapped in try/except BaseException) hits WORK_LIMIT deterministically.
    loop_src = """
def generate(n):
    while True:
        try:
            for _ in range(100000):
                pass
        except BaseException:
            pass
    return [0.0] * n
"""
    with pytest.raises(ProgramRunError) as exc_info:
        run_python_program(
            loop_src,
            mode="batch",
            entrypoint_name="generate",
            arity=1,
            n=10,
            config=RunConfig(work_limit=5_000, cpu_limit_s=1.0),
        )
    assert exc_info.value.kind in (RunErrorKind.WORK_LIMIT, RunErrorKind.TIMEOUT)

    # Dynamic eval loop cannot bypass sys.monitoring metering.
    eval_loop_src = """
def generate(n):
    return [float(len(eval('[0 for _ in range(20000)]')))] * n
"""
    with pytest.raises(ProgramRunError) as eval_exc:
        run_python_program(
            eval_loop_src,
            mode="batch",
            entrypoint_name="generate",
            arity=1,
            n=5,
            config=RunConfig(work_limit=5_000),
        )
    assert eval_exc.value.kind is RunErrorKind.WORK_LIMIT

    # Tight CPU timeout with generous work_limit triggers TIMEOUT.
    cpu_hog_src = """
def generate(n):
    x = 0
    for i in range(50_000_000):
        x ^= i
    return [float(x)] * n
"""
    with pytest.raises(ProgramRunError) as timeout_exc:
        run_python_program(
            cpu_hog_src,
            mode="batch",
            entrypoint_name="generate",
            arity=1,
            n=5,
            config=RunConfig(work_limit=10**9, cpu_limit_s=0.15),
        )
    assert timeout_exc.value.kind is RunErrorKind.TIMEOUT

    # Huge allocation exceeding RLIMIT_AS triggers MEMORY_LIMIT cleanly.
    oom_src = """
def generate(n):
    buf = bytearray(5 << 30)
    return [float(len(buf))] * n
"""
    with pytest.raises(ProgramRunError) as oom_exc:
        run_python_program(
            oom_src,
            mode="batch",
            entrypoint_name="generate",
            arity=1,
            n=3,
        )
    assert oom_exc.value.kind is RunErrorKind.MEMORY_LIMIT

    # Committed physical RSS exceeding rss_limit_mb (below 4 GiB RLIMIT_AS) triggers MEMORY_LIMIT.
    rss_src = """
def generate(n):
    buf = bytearray(140 << 20)
    for i in range(0, len(buf), 4096):
        buf[i] = 1
    return [float(buf[0])] * n
"""
    with pytest.raises(ProgramRunError) as rss_exc:
        run_python_program(
            rss_src,
            mode="batch",
            entrypoint_name="generate",
            arity=1,
            n=3,
            config=RunConfig(rss_limit_mb=96),
        )
    assert rss_exc.value.kind is RunErrorKind.MEMORY_LIMIT


@pytest.mark.usefixtures("linux_confined")
def test_seed42_r_words_consumed_billed_into_c_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `seed42_r` maps to `seed42.r_rng` and bills `words_consumed` deltas into `c_work`."""
    has_real_rrng = (REPO_ROOT / "seed42" / "r_rng.py").is_file()
    if not has_real_rrng:
        stub_r_rng = (
            "ALLOWED_EXPORTS = ('RRng', 'RStream', 'r_round_even')\n"
            "class RRng:\n"
            "    def __init__(self, seed, *, skip_words=0):\n"
            "        self._words = int(skip_words)\n"
            "        self._state = int(seed)\n"
            "    @property\n"
            "    def words_consumed(self):\n"
            "        return self._words\n"
            "    def skip(self, words):\n"
            "        self._words += int(words)\n"
            "    def runif(self, n):\n"
            "        self._words += int(n)\n"
            "        return [0.25] * int(n)\n"
            "RStream = RRng\n"
            "def r_round_even(x, digits=0):\n"
            "    return round(x, digits)\n"
        ).encode("utf-8")
        real_get_data = pkgutil.get_data

        def _patched_get_data(package: str, resource: str) -> bytes | None:
            if package == "seed42" and resource == "r_rng.py":
                return stub_r_rng
            return real_get_data(package, resource)

        monkeypatch.setattr(pkgutil, "get_data", _patched_get_data)

    src = """
import seed42_r

def generate(n):
    rng = seed42_r.RRng(42, skip_words=1000)
    rng.skip(500)
    return list(rng.runif(n))
"""
    res = run_python_program(src, mode="batch", entrypoint_name="generate", arity=1, n=10)
    assert len(res.predictions) == 10
    assert res.c_work >= 1510
    assert res.work_units == res.py_steps + res.c_work
    assert res.speed_bits > 0  # 1510+ > 64 * 10 = 640

    # Excessive skip_words is rejected immediately via projected work limit.
    huge_skip_src = """
import seed42_r

def generate(n):
    rng = seed42_r.RRng(42, skip_words=10_000_000)
    return list(rng.runif(n))
"""
    with pytest.raises(ProgramRunError) as exc_info:
        run_python_program(
            huge_skip_src,
            mode="batch",
            entrypoint_name="generate",
            arity=1,
            n=5,
            config=RunConfig(work_limit=10_000),
        )
    assert exc_info.value.kind is RunErrorKind.WORK_LIMIT


# ----------------------------------------- Two-Hashseed Determinism Gate
@pytest.mark.usefixtures("linux_confined")
def test_two_hashseed_determinism_gate_catches_set_order_drift() -> None:
    nondet_src = """
def generate(n):
    items = {"a", "b", "c", "d", "e", "f", "g", "h"}
    first = next(iter(items))
    return [float(ord(first))] * n
"""
    # Without determinism check it runs under PYTHONHASHSEED=0 cleanly.
    single = run_python_program(
        nondet_src,
        mode="batch",
        entrypoint_name="generate",
        arity=1,
        n=4,
        config=RunConfig(check_determinism=False),
    )
    assert len(single.predictions) == 4

    # With check_determinism=True, hash seeds 0 vs 42 diverge -> NONDETERMINISTIC.
    with pytest.raises(ProgramRunError) as exc_info:
        run_python_program(
            nondet_src,
            mode="batch",
            entrypoint_name="generate",
            arity=1,
            n=4,
            config=RunConfig(check_determinism=True),
        )
    assert exc_info.value.kind is RunErrorKind.NONDETERMINISTIC


# ----------------------------------------- Scientific Callables & Methods (NumPy / SciPy)
def test_costed_callable_preserves_ufunc_and_distribution_methods() -> None:
    """Verify callable objects with methods (like NumPy ufuncs & SciPy stats) keep methods & bill work."""
    import types
    from seed42.py_runner import _WorkTracker, _build_costed_module

    class _StubDist:
        identity = 0

        def __call__(self, loc: float = 0.0) -> "_StubDist":
            self._loc = loc
            return self

        def ppf(self, q: float) -> float:
            return float(getattr(self, "_loc", 0.0)) + q

        def reduce(self, xs: list[float]) -> float:
            return sum(xs)

    mod = types.ModuleType("demo_sci")
    mod.norm = _StubDist()  # type: ignore[attr-defined]
    tracker = _WorkTracker(work_limit=10_000)
    proxy = _build_costed_module("demo_sci", mod, tracker)

    assert proxy.norm.identity == 0
    assert proxy.norm.ppf(0.5) == 0.5
    assert proxy.norm.reduce([1.0, 2.0, 3.0, 4.0]) == 10.0
    assert proxy.norm(2.0).ppf(0.5) == 2.5
    assert tracker.c_work >= 6
    with pytest.raises(AttributeError):
        tracker.py_steps = 0  # type: ignore[misc]


@pytest.mark.usefixtures("linux_confined")
def test_live_numpy_ufunc_methods_and_scipy_stats_when_installed() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    src = """
import numpy as np
from scipy import integrate, stats

def generate(n):
    z = float(stats.norm.ppf(0.5))
    fz = float(stats.norm(loc=2.0, scale=3.0).ppf(0.5))
    red = float(np.add.reduce(np.arange(10)))
    acc = float(np.add.accumulate(np.array([1.0, 2.0, 3.0]))[-1])
    out = float(np.add.outer(np.array([1.0, 2.0]), np.array([3.0, 4.0])).sum())
    area = float(integrate.quad(lambda x: 1.0, 0.0, 1.0)[0])
    return [z + fz + red + acc + out + area] * n
"""
    res = run_python_program(
        src,
        mode="batch",
        entrypoint_name="generate",
        arity=1,
        n=4,
        config=RunConfig(check_determinism=True),
    )
    assert res.confined is True
    assert all(abs(v - 74.0) < 1e-9 for v in res.predictions)
    assert res.c_work > 0
