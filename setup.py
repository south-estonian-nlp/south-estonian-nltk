"""Build the optional C module. Everything else is in pyproject.toml.

Without a C compiler the package still installs, and _hfst.py runs in Python instead.
SE_PURE_PYTHON=1 leaves the module out, for a wheel that works everywhere.
"""
import os
import sys
import sysconfig

from setuptools import Extension, setup

if os.environ.get("SE_PURE_PYTHON"):
    setup()
else:
    # One wheel per platform for Python 3.11 and later. Free-threaded Python has no stable ABI.
    stable = not sysconfig.get_config_var("Py_GIL_DISABLED")
    setup(
        ext_modules=[Extension(
            "south_estonian_nltk._fst", ["src/south_estonian_nltk/_fst.c"], optional=True,
            define_macros=[("Py_LIMITED_API", "0x030B0000")] if stable else [], py_limited_api=stable,
            # CFLAGS in the environment replaces the default optimisation.
            extra_compile_args=[] if sys.platform == "win32" else ["-O2"],
        )],
        options={"bdist_wheel": {"py_limited_api": "cp311"}} if stable else {},
    )
