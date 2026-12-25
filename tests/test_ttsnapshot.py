import hashlib
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import ttsnapshot
from tools.ttsnapshot import freeze


def put(root, name, data=b''):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job, self.tree = self.root/'job', self.root/'tree'
        self.job.mkdir()
        self.init = put(self.tree, 'rapidtt/__init__.py')
        self.code = put(self.tree, 'rapidtt/run.py', b'one\ntwo\nthree\n')
        put(self.tree, 'config/1214.json', b'{}')
        put(self.tree, 'tests/test_run.py', b'test')

    def test_job_outputs_and_checksums(self):
        # What a job does not take from the tree. The library comes from tools/native.py, whatever lies around here.
        for name in ('native/file.cpp', 'weights/file', 'rapidtt/__pycache__/ignore.pyc', 'env.sh', 'librapidtt.so'):
            put(self.tree, name, b'not this')
        extras = [put(self.root, n, b'\x7fELF\0\xff') for n in ('librapidtt.so', 'teacher.in')]
        digest = freeze(self.job, self.tree, extras)
        self.assertEqual({p.name for p in self.job.iterdir()}, {'source.tar', 'candidate.sha256'})
        manifest = (self.job / 'candidate.sha256').read_bytes()
        self.assertEqual(digest, hashlib.sha256(manifest).hexdigest())
        names = ['rapidtt/__init__.py', 'rapidtt/run.py', 'tests/test_run.py', 'config/1214.json', 'librapidtt.so', 'teacher.in']
        self.assertEqual([line[66:] for line in manifest.decode().splitlines()], sorted(names))
        extracted = self.root / 'extracted'
        with tarfile.open(self.job / 'source.tar', 'r:') as tar:
            self.assertCountEqual(tar.getnames(), names + ['candidate.sha256'])
            tar.extractall(extracted, filter='data')
        self.assertEqual((extracted / 'candidate.sha256').read_bytes(), manifest)
        self.assertEqual((extracted / 'librapidtt.so').read_bytes(), b'\x7fELF\0\xff')
        subprocess.run(['sha256sum', '--strict', '--check', 'candidate.sha256'], cwd=extracted,
                       stdout=subprocess.PIPE, check=True)
        another = self.root / 'another'
        another.mkdir()
        self.code.touch()
        self.assertEqual(freeze(another, self.tree, extras[::-1]), digest)
        self.assertEqual((another / 'source.tar').read_bytes(), (self.job / 'source.tar').read_bytes())
        with self.assertRaises(FileExistsError):
            freeze(self.job, self.tree)
        third = self.root / 'third'
        third.mkdir()
        self.assertNotEqual(freeze(third, self.tree, extras, changed={'config/1214.json': b'[]'}), digest)
        with tarfile.open(third / 'source.tar') as tar:
            self.assertEqual(tar.extractfile('config/1214.json').read(), b'[]')
            self.assertIn(hashlib.sha256(b'[]').hexdigest().encode(), tar.extractfile('candidate.sha256').read())

    def reject(self, *extras):
        with self.assertRaises(ValueError):
            freeze(self.job, self.tree, extras)
        self.assertFalse(list(self.job.iterdir()))

    def test_unsafe_paths_and_an_incomplete_tree(self):
        for name in ('env.sh', 'python', 'weights', 'source.tar', 'candidate.sha256', 'bad\n.in', '.hidden.in', '-bad.in',
                     'prior.npz', 'libother.so', 'librapidtt.so.1'):
            with self.subTest(name=name):
                self.reject(put(self.root, name))
        self.reject(put(self.root, 'a/teacher.in'), put(self.root, 'b/teacher.in'))
        (self.root / 'link.in').symlink_to(self.code)
        self.reject(self.root / 'link.in')
        for name in ('bad\\name.py', 'bad\nname.py', 'librapidtt.so'):
            put(self.tree, 'rapidtt/' + name)
            self.reject()
            (self.tree / 'rapidtt' / name).unlink()
        os.mkfifo(self.tree / 'rapidtt/pipe')
        self.reject()
        (self.tree / 'rapidtt/pipe').unlink()
        (self.tree / 'config').rename(self.tree / 'other')
        self.reject()
        (self.tree / 'config').symlink_to('other')
        self.reject()
        (self.tree / 'config').unlink()
        (self.tree / 'other').rename(self.tree / 'config')
        self.init.unlink()
        self.reject()

    def test_an_edit_during_the_snapshot_aborts(self):
        read = ttsnapshot._read
        for edit in (lambda: self.code.write_bytes(b'changed'), lambda: put(self.tree, 'rapidtt/new.py')):
            with self.subTest(), patch.object(ttsnapshot, '_read', lambda *args: (edit(), read(*args))[1]):
                self.reject()


if __name__ == '__main__':
    unittest.main()
