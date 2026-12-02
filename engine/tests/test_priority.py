"""set_priority() and its inheritance by worker processes.

Each case runs in a fresh subprocess, because a lowered priority cannot be
raised again without privileges and would slow every later test in this run.
"""

import os
import subprocess
import sys
import tempfile
import unittest

import tests._context as ctx  # noqa: F401  (chdir + sys.path)

from src.pipeline.priority import set_priority

# A file, not `python -c`: a spawned worker re-imports its parent's __main__
# to find its target function, and there is nothing to import from -c.
SCRIPT = r'''
import multiprocessing, os, sys
sys.path.insert(0, sys.argv[1])
from src.pipeline.priority import set_priority

def child_nice(q):
    q.put(os.getpriority(os.PRIO_PROCESS, 0))

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    before = os.getpriority(os.PRIO_PROCESS, 0)
    assert set_priority(sys.argv[2])
    after = os.getpriority(os.PRIO_PROCESS, 0)
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=child_nice, args=(q,))
    p.start(); child = q.get(timeout=30); p.join()
    print(before, after, child)
'''


@unittest.skipIf(sys.platform == 'win32', 'nice values are POSIX only')
class TestSetPriority(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.script = os.path.join(cls.tmp.name, 'nice_probe.py')
        with open(cls.script, 'w') as f:
            f.write(SCRIPT)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_level(self, level, nice_prefix=()):
        out = subprocess.run([*nice_prefix, sys.executable, self.script, ctx.DIR_ENGINE, level],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return tuple(map(int, out.stdout.split()))

    def test_levels_and_inheritance(self):
        for level, expected in (('low', 19), ('medium', 10)):
            with self.subTest(level=level):
                before, after, child = self.run_level(level)
                self.assertEqual(after, max(before, expected))
                self.assertEqual(child, after)

    def test_high_leaves_priority_alone(self):
        before, after, child = self.run_level('high')
        self.assertEqual((after, child), (before, before))

    def test_never_raises_priority(self):
        # Started at nice 19, asking for medium (10) must not raise it.
        before, after, child = self.run_level('medium', nice_prefix=('nice', '-n', '19'))
        self.assertEqual((before, after, child), (19, 19, 19))

    def test_rejects_unknown_level(self):
        with self.assertRaises(ValueError):
            set_priority('urgent')


if __name__ == '__main__':
    unittest.main()
