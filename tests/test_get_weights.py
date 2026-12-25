"""tools/get_weights.py against a server of this process that answers as huggingface.co does. No card and no network."""
import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib import parse

from tools import get_weights as tool


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Repository:
    """files: {path: bytes}. cut: {path: bytes after which the first answer for it ends}. elsewhere: paths that are answered
    by a redirect to another host name, as huggingface.co does for big files."""
    def __init__(self, files, repo='org/name'):
        self.files, self.repo, self.cut, self.elsewhere, self.asked, self.tokens = files, repo, {}, set(), [], []

    def __enter__(self):
        repository = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                repository.answer(self)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def answer(self, h):
        path = parse.unquote(h.path)
        prefix = f'/{self.repo}/resolve/main/'
        if path.startswith('/cdn/'):
            name = path.removeprefix('/cdn/')
            self.tokens.append(('cdn', h.headers.get('Authorization')))
        else:
            name = path.removeprefix(prefix) if path.startswith(prefix) else None
            self.tokens.append(('hub', h.headers.get('Authorization')))
            if name in self.elsewhere:
                h.send_response(302)
                h.send_header('Location', f'http://localhost:{self.server.server_port}/cdn/{parse.quote(name)}')
                h.end_headers()
                return
        if name not in self.files:
            h.send_error(404)
            return
        data = self.files[name]
        start = int(h.headers.get('Range', 'bytes=0-')[6:-1])
        self.asked.append((name, start))
        h.send_response(206 if start else 200)
        h.send_header('Content-Length', str(len(data)-start))
        h.end_headers()
        end = self.cut.pop(name, len(data))
        h.wfile.write(data[start:end])


def listing(files, split=None):
    """files: {path: (bytes, levels, on)}. split: {path: size of its parts}. -> (what the repository holds, files.json)"""
    held, entries = {}, []
    for path, (data, levels, on) in files.items():
        entry = dict(path=path, size=len(data), sha256=digest(data), levels=levels, on=on)
        if size := (split or {}).get(path):
            entry['parts'] = []
            for k in range(0, len(data), size):
                part = f'{path}.part{k//size:02d}'
                held[part] = data[k:k+size]
                entry['parts'].append(dict(path=part, size=len(data[k:k+size]), sha256=digest(data[k:k+size])))
        else:
            held[path] = data
        entries.append(entry)
    found = dict(format=1, model='toy', levels=dict(standard=dict(fits=['1x1', '1x2', '2x1']), high={}), files=entries)
    held['toy/files.json'] = json.dumps(found).encode()
    return held, found


ALL = ['1', '2/0', '2/1']
FILES = {'toy/standard/index.json': (b'{"standard": 1}', ['standard'], ALL),
         'toy/standard/ends.bin': (bytes(range(256))*4000, ['standard'], ALL),
         'toy/high/ends.bin': (bytes(range(256))*4000, ['high'], ALL),           # the same content
         'toy/high/experts.bin': (os.urandom(100_000), ['high'], ALL),
         'toy/first.bin': (os.urandom(70_000), ['standard'], ['1', '2/0']),
         'toy/second.bin': (os.urandom(60_000), ['standard'], ['1', '2/1']),
         'official/engram-rows.bin': (os.urandom(250_000), ['standard', 'high'], ['1', '2/0']),
         'releases/toy/tokenizer.json': (b'{"tokenizer": 0}', ['standard', 'high'], ALL)}


class Get(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        held, self.found = listing(FILES, split={'official/engram-rows.bin': 90_000})
        self.repository = self.enterContext(Repository(held))
        self.enterContext(patch.dict(os.environ, dict(HF_ENDPOINT=self.repository.url, HF_TOKEN='secret', HF_HOME=str(self.dir/'none'))))
        self.enterContext(patch.object(tool.time, 'sleep', lambda s: None))
        self.to = self.dir/'weights'

    def get(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                self.assertEqual(tool.main(['--repo', 'org/name', '--dir', str(self.to), *args]), status)
            except SystemExit as exc:
                return str(exc)
        return out.getvalue()+err.getvalue()

    def have(self):
        return {str(p.relative_to(self.to)): p.read_bytes() for p in self.to.rglob('*') if p.is_file() and not p.name.startswith('.')}

    def wanted(self, level, on):
        return {path: data for path, (data, levels, where) in FILES.items() if level in levels and on in where}

    def test_one_host(self):
        self.get('toy', '--cards', '2')
        self.assertEqual(self.have(), self.wanted('standard', '1'))
        self.assertEqual({name for name, _ in self.repository.asked if name.endswith(('.part00', '.part02'))},
                         {'official/engram-rows.bin.part00', 'official/engram-rows.bin.part02'})

    def test_without_a_repository_named_it_is_that_of_the_model(self):
        held, _ = listing(FILES, split={'official/engram-rows.bin': 90_000})
        with Repository(held, repo='Drednauts/rapidtt-toy') as repository, patch.dict(os.environ, HF_ENDPOINT=repository.url), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main(['toy', '--cards', '2', '--dir', str(self.to)]), 0)
        self.assertEqual(self.have(), self.wanted('standard', '1'))

    def test_two_hosts_and_the_front(self):
        self.get('toy', '--cards', '2', '--host', '1')
        self.assertEqual(self.have(), self.wanted('standard', '2/1'))
        self.to = self.dir/'front'
        self.get('toy:high', '--front')
        self.assertEqual(self.have(), {'releases/toy/tokenizer.json': FILES['releases/toy/tokenizer.json'][0]})

    def test_nothing_twice(self):
        self.get('toy', '--cards', '1')
        del self.repository.asked[:]
        said = self.get('toy:high', '--cards', '1')
        self.assertEqual(self.have(), self.wanted('standard', '1') | self.wanted('high', '1'))
        self.assertEqual({name for name, _ in self.repository.asked}, {'toy/files.json', 'toy/high/experts.bin'})
        self.assertEqual((self.to/'toy/high/ends.bin').stat().st_ino, (self.to/'toy/standard/ends.bin').stat().st_ino)
        self.assertIn('To download: 1 files', said)
        del self.repository.asked[:]
        self.get('toy', '--cards', '1')
        self.assertEqual([name for name, _ in self.repository.asked], ['toy/files.json'])

    def test_it_goes_on_where_it_was(self):
        # A connection that breaks, in this run and in one that is stopped.
        self.repository.cut = {'toy/standard/ends.bin': 300_000, 'official/engram-rows.bin.part01': 1000}
        with patch.object(tool, 'CHUNK', 1 << 12), patch.object(tool, 'SAVE', 1 << 12):
            self.get('toy', '--cards', '1')
        self.assertEqual(self.have(), self.wanted('standard', '1'))
        self.assertIn(('toy/standard/ends.bin', 300_000), self.repository.asked)
        self.assertIn(('official/engram-rows.bin.part01', 1000), self.repository.asked)

        self.to = self.dir/'again'
        self.repository.cut = {'official/engram-rows.bin.part01': 5000}
        with patch.object(tool, 'TRIES', 1), patch.object(tool, 'CHUNK', 1 << 12):
            self.assertIn('start the same command again', self.get('toy', '--cards', '1', '--jobs', '1'))
        self.assertTrue((self.to/'official/engram-rows.bin.part').is_file())
        self.assertFalse((self.to/'official/engram-rows.bin').exists())
        del self.repository.asked[:]
        self.get('toy', '--cards', '1')
        self.assertEqual(self.have(), self.wanted('standard', '1'))
        self.assertIn(('official/engram-rows.bin.part01', 5000), self.repository.asked)
        self.assertNotIn(('official/engram-rows.bin.part00', 0), self.repository.asked)

    def test_every_byte_is_checked(self):
        self.repository.files['toy/first.bin'] = bytes(70_000)
        self.assertIn('another SHA-256', self.get('toy', '--cards', '1'))
        self.assertFalse((self.to/'toy/first.bin').exists())
        self.repository.files['toy/first.bin'] = FILES['toy/first.bin'][0]
        self.get('toy', '--cards', '1')
        # A file that has been damaged since is found by --check, and fetched again.
        path = self.to/'toy/second.bin'
        stat = path.stat()
        path.write_bytes(bytes(60_000))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        del self.repository.asked[:]
        self.get('toy', '--cards', '1')
        self.assertEqual(path.read_bytes(), bytes(60_000))
        self.get('toy', '--cards', '1', '--check')
        self.assertEqual(path.read_bytes(), FILES['toy/second.bin'][0])

    def test_a_file_of_somebody_else(self):
        path = self.to/'toy/first.bin'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'mine')
        self.assertIn('--replace', self.get('toy', '--cards', '1'))
        self.assertEqual(path.read_bytes(), b'mine')
        self.get('toy', '--cards', '1', '--replace')
        self.assertEqual(path.read_bytes(), FILES['toy/first.bin'][0])

    def test_refusals(self):
        self.assertIn('does not fit on 2x2', self.get('toy', '--cards', '4', '--host', '0'))
        self.assertIn('levels high, standard', self.get('toy:tiny', '--cards', '1'))
        self.assertIn('even number', self.get('toy', '--cards', '1', '--host', '0'))
        self.assertIn('how many cards', self.get('toy'))
        self.assertIn('404', self.get('other', '--cards', '1'))
        self.assertFalse(self.have())

    def test_the_token_stays_with_its_server(self):
        self.repository.elsewhere = {'toy/first.bin'}
        self.get('toy', '--cards', '1')
        self.assertEqual(self.have(), self.wanted('standard', '1'))
        self.assertEqual({token for where, token in self.repository.tokens if where == 'hub'}, {'Bearer secret'})
        self.assertEqual({token for where, token in self.repository.tokens if where == 'cdn'}, {None})

    def test_spare_copies(self):
        entry = next(e for e in self.found['files'] if e['path'] == 'toy/second.bin')
        entry['spare'] = ['2/0']
        self.repository.files['toy/files.json'] = json.dumps(self.found).encode()
        self.get('toy', '--cards', '2', '--host', '0')
        self.assertNotIn('toy/second.bin', self.have())
        self.get('toy', '--cards', '2', '--host', '0', '--spare')
        self.assertEqual(self.have(), self.wanted('standard', '2/0') | {'toy/second.bin': FILES['toy/second.bin'][0]})

    def test_list(self):
        said = self.get('toy', '--cards', '1', '--list')
        self.assertIn('toy/standard/ends.bin', said)
        self.assertFalse(self.to.exists())


if __name__ == '__main__':
    unittest.main()
