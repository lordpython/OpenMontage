"""Tests for math_animate scene_code safety scan (issue #219).

math_animate executes caller-supplied Python via Manim. The static scan blocks
the constructs an attack needs (system/network/subprocess/secret access) while
leaving genuine math-animation scenes untouched, and can be bypassed only with
an explicit allow_unsafe_code opt-out.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tools.graphics.math_animate import MathAnimate  # noqa: E402

SAFE_SCENE = (
    "from manim import *\n"
    "import numpy as np\n"
    "import math\n"
    "class Demo(Scene):\n"
    "    def construct(self):\n"
    "        self.play(Create(Circle(radius=np.pi / math.tau)))\n"
)


def test_safe_scene_passes_scan():
    assert MathAnimate._scan_scene_code(SAFE_SCENE) == []


@pytest.mark.parametrize(
    "snippet, needle",
    [
        ("import os\nos.environ", "import 'os'"),
        ("import subprocess", "import 'subprocess'"),
        ("import socket", "import 'socket'"),
        ("from urllib.request import urlopen", "from 'urllib.request' import ..."),
        ("import requests", "import 'requests'"),
    ],
)
def test_blocks_dangerous_imports(snippet, needle):
    code = f"from manim import *\n{snippet}\nclass S(Scene):\n    def construct(self):\n        pass\n"
    violations = MathAnimate._scan_scene_code(code)
    assert needle in violations


@pytest.mark.parametrize("call", ["eval", "exec", "compile", "open", "__import__"])
def test_blocks_dangerous_calls(call):
    code = (
        "from manim import *\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        f"        {call}('x')\n"
    )
    assert f"use of '{call}'" in MathAnimate._scan_scene_code(code)


def test_blocks_no_import_builtins_secret_read():
    # Regression for the reported bypass: no dangerous import, secret read via
    # __builtins__ indexing. The whole expression roots on the bare __builtins__
    # name (the 'open' inside [] is a string literal), so blocking that name
    # blocks the payload.
    code = (
        "from manim import *\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        __builtins__['open']('.env').read()\n"
    )
    assert "use of '__builtins__'" in MathAnimate._scan_scene_code(code)


def test_blocks_getattr_reflection_bypass():
    # getattr-based attribute reflection is a classic denylist evasion; blocking
    # the getattr name removes the primitive.
    code = (
        "from manim import *\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        cls = getattr(object(), '__class__')\n"
    )
    assert "use of 'getattr'" in MathAnimate._scan_scene_code(code)


def test_blocks_aliased_dangerous_builtin():
    # Binding a blocked builtin to another name must still trip on the name use.
    code = (
        "from manim import *\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        f = open\n"
        "        f('.env')\n"
    )
    assert "use of 'open'" in MathAnimate._scan_scene_code(code)


def test_blocks_sandbox_escape_dunders():
    code = (
        "from manim import *\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        ().__class__.__bases__[0].__subclasses__()\n"
    )
    violations = MathAnimate._scan_scene_code(code)
    assert "dunder attribute access '.__class__'" in violations
    assert "dunder attribute access '.__bases__'" in violations
    assert "dunder attribute access '.__subclasses__'" in violations


def test_blocks_builtins_module_via_print_self():
    # Regression for the reported no-import bypass: print.__self__ is the
    # builtins module, reachable without an import, a bare open/__builtins__/
    # getattr, or a blocked name. Blocking all reflection dunders closes it.
    code = (
        "from manim import *\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        print.__self__.open('.env').read()\n"
    )
    assert "dunder attribute access '.__self__'" in MathAnimate._scan_scene_code(code)


def test_super_init_is_allowed():
    # A legitimate custom Mobject with super().__init__() must not be blocked —
    # __init__ (and __name__) are the only permitted dunders.
    code = (
        "from manim import *\n"
        "class Widget(VGroup):\n"
        "    def __init__(self, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.add(Circle())\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        self.add(Widget())\n"
    )
    assert MathAnimate._scan_scene_code(code) == []


def test_syntax_error_defers_to_manim():
    # A parse failure must not mask as a safety violation; Manim reports it.
    assert MathAnimate._scan_scene_code("class S(Scene):\n  def construct(self)\n") == []


def test_execute_blocks_dangerous_code_before_running_manim(monkeypatch):
    # Pretend manim is installed so execute() reaches the safety gate rather
    # than short-circuiting on a missing binary. The scan must reject before any
    # subprocess runs.
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/manim")

    def boom(*a, **k):  # subprocess must never be reached
        raise AssertionError("subprocess.run should not be called for blocked code")

    monkeypatch.setattr("subprocess.run", boom)

    dangerous = (
        "from manim import *\n"
        "import os\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        print(os.environ)\n"
    )
    result = MathAnimate().execute({"scene_code": dangerous})
    assert result.success is False
    assert "safety scan" in result.error
    assert "allow_unsafe_code" in result.error


def test_allow_unsafe_code_bypasses_scan(monkeypatch):
    # With the opt-out, execution proceeds past the scan to Manim (which we stub
    # to fail); the failure must NOT be the safety-scan message.
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/manim")

    class FakeProc:
        returncode = 1
        stderr = "manim ran"
        stdout = ""

    monkeypatch.setattr("subprocess.run", lambda *a, **k: FakeProc())

    dangerous = (
        "from manim import *\n"
        "import os\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        print(os.environ)\n"
    )
    result = MathAnimate().execute({"scene_code": dangerous, "allow_unsafe_code": True})
    assert result.success is False
    assert "safety scan" not in (result.error or "")


# --- Re-export bypasses (#864 / #865): imports are an allowlist and module
# internals are unreachable, without the scan importing anything itself. ---
_HDR = "from manim import *\n"


@pytest.mark.parametrize(
    "body",
    [
        # alias through a function return / class attribute / container
        "import random\ndef g():\n    return random\ng()._os.getcwd()\n",
        "import random\nclass S(Scene):\n    m = random\n    def construct(self):\n        self.m._os.getcwd()\n",
        "import random\nmods = [random]\nmods[0]._os.getcwd()\n",
        "import random\nimport zipfile\n",
        "from random import _os\n",
        "import random as r\nr._os.system('id')\n",
        # reflection helpers that take attribute names as strings
        "import operator, random\noperator.attrgetter('_os')(random).getcwd()\n",
        "import inspect, random\ndict(inspect.getmembers(random))['_os'].getcwd()\n",
        # the module that implements os, and relative imports
        "import posix\nposix.getcwd()\n",
        "from . import helpers\n",
        # public re-exports and file/native access through allowed modules
        "import typing\ntyping.sys.modules\n",
        "import numpy as np\nnp.ctypeslib.ctypes.CDLL(None)\n",
        "import numpy as np\nnp.loadtxt('/etc/hosts', dtype=str)\n",
        "from numpy import load\n",
        "from scipy.io import loadmat\n",
        "import typing\ndef f(x: 'int'):\n    pass\ntyping.get_type_hints(f)\n",
        # a module leaked through `from manim import *`
        "os.getcwd()\n",
        # str.format walks attributes named inside the template
        "import random\nText('{0._os.environ}'.format(random))\n",
        "import random\nt = '{0._os}'\nText(t.format(random))\n",
        # modules whose import has side effects must not even be named
        "from unittest.__main__ import x\n",
        "from this import s\n",
    ],
)
def test_blocks_reexport_and_reflection_bypasses(body):
    assert MathAnimate._scan_scene_code(_HDR + body), body


def test_scan_does_not_import_named_modules(monkeypatch):
    # The scan must stay static: naming a module in scene_code never imports it.
    import builtins
    real_import = builtins.__import__
    seen = []

    def spy(name, *a, **k):
        seen.append(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", spy)
    MathAnimate._scan_scene_code(_HDR + "from unittest.__main__ import x\nimport antigravity\n")
    assert "unittest.__main__" not in seen and "antigravity" not in seen


def test_typical_scene_with_helpers_still_passes():
    code = (
        _HDR
        + "import numpy as np\nimport math, random, itertools\nfrom typing import List\n"
        "from scipy.special import comb\n"
        "class Demo(Scene):\n"
        "    def _axes(self) -> Axes:\n"
        "        return Axes(x_range=[0, 2 * math.pi], y_range=[-1, 1])\n"
        "    def construct(self):\n"
        "        ax = self._axes()\n"
        "        pts: List[float] = [random.random() for _ in range(5)]\n"
        "        label = Text('{} points, C={}'.format(len(pts), comb(5, 2)))\n"
        "        self.play(Create(ax), Write(label), Create(ax.plot(np.sin)))\n"
        "        self.wait(0.5)\n"
    )
    assert MathAnimate._scan_scene_code(code) == []
