"""lower_priority() and its inheritance by worker processes.

Each case runs in a fresh subprocess, because a lowered priority cannot be
raised again without privileges and would slow every later test in this run.
"""

import os
import subprocess
import sys
import tempfile
import unittest

import tests._context as ctx  # noqa: F401  (chdir + sys.path)

from src.pipeline.priority import NICE_TARGET

# A file, not `python -c`: a spawned worker re-imports its parent's __main__
# to find its target function, and there is nothing to import from -c.
SCRIPT = r'''
import multiprocessing, os, sys
sys.path.insert(0, sys.argv[1])
from src.pipeline.priority import lower_priority

def child_nice(q):
    q.put(os.getpriority(os.PRIO_PROCESS, 0))

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    before = os.getpriority(os.PRIO_PROCESS, 0)
    assert lower_priority()
    after = os.getpriority(os.PRIO_PROCESS, 0)
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=child_nice, args=(q,))
    p.start(); child = q.get(timeout=30); p.join()
    print(before, after, child)
'''


@unittest.skipIf(sys.platform == 'win32', 'nice values are POSIX only')
class TestLowerPriority(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.script = os.path.join(cls.tmp.name, 'nice_probe.py')
        with open(cls.script, 'w') as f:
            f.write(SCRIPT)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_probe(self, nice_prefix=()):
        out = subprocess.run([*nice_prefix, sys.executable, self.script, ctx.DIR_ENGINE],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return tuple(map(int, out.stdout.split()))

    def test_lowers_priority_and_workers_inherit_it(self):
        before, after, child = self.run_probe()
        self.assertEqual(after, max(before, NICE_TARGET))
        self.assertEqual(child, after)

    def test_never_raises_priority(self):
        # Started at nice 19, lowering to 10 must leave it at 19.
        self.assertEqual(self.run_probe(nice_prefix=('nice', '-n', '19')), (19, 19, 19))


if __name__ == '__main__':
    unittest.main()
