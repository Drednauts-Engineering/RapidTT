"""librapidtt.so: tools/native.py builds it once per content, and it has exactly the functions that somebody calls."""
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import native

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT/'native').is_dir() and shutil.which('cmake') and shutil.which('c++'), 'needs a checkout, cmake and c++')
class Build(unittest.TestCase):
    def setUp(self):
        self.tree = Path(self.enterContext(TemporaryDirectory()))/'tree'
        self.tree.mkdir()
        shutil.copy(ROOT/'CMakeLists.txt', self.tree)
        shutil.copytree(ROOT/'native', self.tree/'native')
        self.enterContext(patch.object(native, 'ROOT', self.tree))

    def test_once_for_every_content(self):
        first = native.library(self.tree)
        with patch.object(native.tempfile, 'TemporaryDirectory', side_effect=AssertionError('built again')):
            self.assertEqual(native.library(self.tree), first)
        exported = {line.split()[-1] for line in subprocess.run(['nm', '-D', '--defined-only', str(first)], check=True,
                                                                stdout=subprocess.PIPE, text=True).stdout.splitlines()}
        called = {name for folder in ('rapidtt', 'tests', 'tools') for path in (ROOT/folder).rglob('*.py')
                  for name in re.findall(r"[.'](rapid_\w+)", path.read_text())}
        # Of the library of the runtime, native/fabric.cpp. rapid_python is no C function: the env.sh of a runtime has it (tools/build-runtime).
        self.assertEqual({name for name in exported if name.startswith('rapid_')},
                         called-{'rapid_pair_context', 'rapid_prefetch_here', 'rapid_prefetch_asked', 'rapid_python'})

        with (self.tree/'native/hyper.cpp').open('a') as f:
            f.write('extern "C" int rapid_more() { return 1; }\n')
        second = native.library(self.tree)
        self.assertNotEqual(second, first)
        self.assertTrue(first.is_file() and second.is_file())
        self.assertEqual(len(os.listdir(first.parents[1])), 2)          # no rest of a build

    def test_it_can_go_to_a_host_with_an_older_system(self):
        """The machine that builds it may have a later C and C++ library than the hosts. It says which versions it needs: none may be later than what Ubuntu 22.04
        and Debian 12 have, or than what TT-NN needs, too (glibc 2.34)."""
        said = subprocess.run(['readelf', '-W', '-V', str(native.library(self.tree))], check=True, stdout=subprocess.PIPE, text=True, env=dict(os.environ, LC_ALL='C')).stdout
        needs = {tuple(name.rsplit('_', 1)) for name in re.findall(r'Name: (\w[\w.]+)', said)}
        oldest = dict(GLIBC='2.34', GLIBCXX='3.4.30', CXXABI='1.3.13', GCC='12.0', GOMP='5.0', OMP='5.0')
        number = lambda version: [int(n) for n in version.split('.')]
        self.assertIn('GLIBC', dict(needs))
        self.assertEqual([need for need in needs if need[0] not in oldest or number(need[1]) > number(oldest[need[0]])], [])

    def test_a_failure_shows_what_the_compiler_said(self):
        (self.tree/'native/hyper.cpp').write_text('int broken = unknown_name;\n')
        with self.assertRaisesRegex(SystemExit, r'(?s)cannot build librapidtt.so.*unknown_name'):
            native.library(self.tree)
        with patch.dict(os.environ, PATH=''), self.assertRaisesRegex(SystemExit, r'cmake and a C\+\+ compiler must be in PATH'):
            native.library(self.tree)


@unittest.skipUnless(shutil.which('c++'), 'needs c++')
class KernelArithmetic(unittest.TestCase):
    def test_the_integer_operations_of_the_data_movers(self):
        """scalar.hpp against IEEE arithmetic (scalar.cpp)."""
        binary = Path(self.enterContext(TemporaryDirectory()))/'scalar'
        subprocess.run(['c++', '-std=c++20', '-O2', '-ffp-contract=off', str(ROOT/'tests/scalar.cpp'), '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    unittest.main()
