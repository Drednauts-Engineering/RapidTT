"""bin/rapidtt: how it looks at a machine, what it makes of its arguments, and how its server starts and ends, without cards. The last part
runs the real frontend and two ranks with the toy engine, on a runtime that is this Python."""
from contextlib import chdir, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.request

from rapidtt import __version__, cli
from tests.srv_harness import release, wait_until

ROOT = Path(__file__).resolve().parents[1]
MODEL = cli.V41


def put(root, name, data):
    path = Path(root)/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
    return path


def pretend(root, slots, ram_gib=122, card_type='p150a', iommu='DMA-FQ'):
    """The files of a host in which PROBE looks. slots: {number of a card: (GT/s, lanes)}."""
    for n, (speed, width) in slots.items():
        put(root, f'dev/tenstorrent/{n}', '')
        for name, data in (('device/current_link_speed', f'{speed} GT/s PCIe'), ('device/current_link_width', str(width)), ('tt_card_type', card_type),
                           ('device/iommu_group/type', iommu)):
            put(root, f'sys/class/tenstorrent/tenstorrent!{n}/{name}', data+'\n')
    put(root, 'proc/meminfo', f'MemTotal:       130954540 kB\nMemFree:  1000 kB\nMemAvailable:   {(ram_gib << 20)+5} kB\n')


def seen(cards=2, ram_gib=122):
    return dict(cards=list(range(cards)), pcie={n: [5, 16] for n in range(cards)}, types=dict.fromkeys(range(cards), 'p150a'),
                iommu=dict.fromkeys(range(cards), 'DMA-FQ'), closed=[], ram_gib=ram_gib, tt_smi=True)


class Folder(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))


class Looking(Folder):
    def test_what_a_host_has(self):
        pretend(self.root, {1: ('16.0', 4), 0: ('32.0', 16), 10: ('8.0', 8)}, ram_gib=95)
        found = cli.probe('localhost', str(self.root))
        self.assertEqual(found['cards'], [0, 1, 10])
        self.assertEqual(found['pcie'], {0: [5, 16], 1: [4, 4], 10: [3, 8]})
        self.assertEqual((found['ram_gib'], found['iommu'][0], found['closed']), (95, 'DMA-FQ', []))
        self.assertEqual(cli.hardware([found]), dict(cards=3, pcie=[[5, 16], [4, 4], [3, 8]], gddr_gib=32, ram_gib=95))
        # Two hosts: what the weaker one has.
        self.assertEqual(cli.hardware([found, seen(2, 60)]), dict(cards=2, pcie=[[5, 16], [4, 4]], gddr_gib=32, ram_gib=60))

    def test_the_file_and_what_is_seen(self):
        home = self.root
        look = lambda host: seen(2, 120)
        machine = cli.Machine(home, look=look)
        self.assertEqual((machine.file, machine.hosts, machine.profile['cards'], machine.profile['ram_gib'], machine.notes), (None, ['localhost'], 2, 120, []))
        self.assertEqual(machine.profile['releases'][MODEL], str(home/'releases'/MODEL))
        # What a person has written counts, and what is not so is said.
        put(home, 'machine.json', json.dumps(dict(hosts=['localhost'], cards=1, pcie=[[4, 16]], gddr_gib=32, ram_gib=80, runtime='/r', weights='/w',
                                                  releases={MODEL: '/x'}, speed={}, measured='../measured.json')))
        machine = cli.Machine(home, look=look)
        self.assertEqual([note.split(':')[0] for note in machine.notes], ['cards', 'pcie', 'ram_gib'])
        self.assertEqual((machine.profile['cards'], machine.profile['ram_gib'], machine.profile['runtime']), (1, 80, '/r'))
        self.assertNotIn('speed', machine.profile)
        self.assertEqual(machine.numbers(), [0])
        self.assertEqual(machine.numbers('1'), [1])
        # --hosts comes before the file, and the hardware of the file is then that of other hosts.
        machine = cli.Machine(home, hosts=['you@a', 'you@b'], look=look)
        self.assertEqual((machine.profile['cards'], machine.profile['ram_gib'], machine.profile['weights'], machine.notes), (2, 120, '/w', []))
        put(home, 'machine.json', json.dumps(dict(hosts=['localhost'], cards=4)))
        with self.assertRaisesRegex(SystemExit, 'cards: .* says 4 on a host, it has 2'):
            cli.Machine(home, look=look).numbers()
        with self.assertRaisesRegex(SystemExit, 'no /dev/tenstorrent'):
            cli.Machine(self.root/'none', look=lambda host: seen(0))

    def test_python_without_a_card(self):
        """tools.convert needs none: bin/rapidtt python runs there."""
        with patch.object(cli, 'probe', lambda host: seen(0)):
            machine = cli.Machine(self.root, look=cli.any_card)
        self.assertEqual((machine.profile['cards'], machine.profile['pcie'], machine.seen[0]['pretended']), (1, [[4, 16]], True))
        with patch.object(cli, 'probe', lambda host: seen(2)):
            self.assertNotIn('pretended', cli.any_card('localhost'))

    def test_how_many_cards(self):
        self.assertEqual(cli.counts(None, 1, 2), [2, 1])
        self.assertEqual(cli.counts(None, 1, 3), [2, 1])
        self.assertEqual(cli.counts(None, 2, 2), [4, 2])
        self.assertEqual(cli.counts(2, 2, 2), [2])
        for cards, hosts, per_host in ((3, 1, 4), (1, 2, 2), (4, 1, 2)):
            with self.assertRaises(SystemExit):
                cli.counts(cards, hosts, per_host)
        self.assertEqual(cli.layout(cli.V41, 4, 1), (2, 2))
        self.assertEqual(cli.layout('qwen4-35b-a3b', 4, 1), (1, 4))
        self.assertEqual(cli.layout(cli.V41, 4, 2), (2, 2))
        self.assertEqual(cli.layout(cli.V41, 1, 1), (1, 1))


class Arguments(unittest.TestCase):
    def test_serve(self):
        args, rest = cli.arguments(['serve', 'qwen4-35b-a3b:high', '--cards', '2', '--port', '9000', '--hosts', 'localhost,you@b', '--host', '0.0.0.0',
                                    '--thinking-budget', 'low=100', '--batch', '4', '--force-include-usage', '--kv-pool=1m'])
        self.assertEqual((args.model, args.cards, args.port, args.hosts, args.host), ('qwen4-35b-a3b:high', 2, 9000, 'localhost,you@b', '0.0.0.0'))
        self.assertEqual(cli.split_options(rest), (['--batch=4', '--kv-pool=1m'], ['--thinking-budget=low=100', '--force-include-usage']))
        args, rest = cli.arguments(['serve', 'qwen4-35b-a3b'])
        self.assertEqual((args.cards, args.port, args.host, args.hosts, rest), (None, 8001, '127.0.0.1', None, []))
        self.assertEqual(cli.model_of('qwen4-35b-a3b'), ('qwen4-35b-a3b', 'standard'))
        for wrong in ('qwen5', 'qwen4-35b-a3b:max'):
            with self.assertRaises(SystemExit):
                cli.model_of(wrong)

    def test_shared_pool(self):
        from rapidtt import launch, serve_worker
        from rapidtt.paged_kv import parse_kv_pool, positions
        self.assertEqual(positions('256k'), 262144)
        self.assertEqual(parse_kv_pool('1.5M'), 1572864)
        self.assertEqual(parse_kv_pool('1048577'), 1052672)
        self.assertIn('--kv-pool=auto', launch.serve_layout([])[2])
        with patch.multiple(serve_worker, GRAPHS={serve_worker.MODEL.name}, kind=lambda spec: SimpleNamespace(people=16)):
            flags = launch.serve_layout(*cli.split_options(['--kv-pool', '512k', '--batch', '16', '--max-model-len', '1m']))[2]
            opts = serve_worker._options(flags)[0]
            self.assertEqual((opts.kv_slots, opts.kv_pool, opts.max_model_len), (16, 1048576, 1048576))
            with self.assertRaisesRegex(SystemExit, '32 rows'):
                serve_worker._options(['--batch=33'])

    def test_version(self):
        with redirect_stdout(io.StringIO()) as said, self.assertRaises(SystemExit) as end:
            cli.arguments(['--version'])
        self.assertEqual((said.getvalue().split()[:2], end.exception.code), (['RapidTT', __version__], 0))

    def test_words_of_other_programs(self):
        with patch.dict(os.environ, RAPIDTT_HOME='/h'):
            args, rest = cli.arguments(['get', 'qwen4-35b-a3b:high', '--cards', '2', '--list'])
            self.assertEqual((str(args.home), rest), ('/h', ['qwen4-35b-a3b:high', '--cards', '2', '--list']))
        args, rest = cli.arguments(['get', 'qwen4-35b-a3b', '--home=/i', '--front'])
        self.assertEqual((str(args.home), rest), ('/i', ['qwen4-35b-a3b', '--front']))
        args, rest = cli.arguments(['python', '--home', '/i', '-m', 'unittest', '--home', 'x'])
        self.assertEqual((str(args.home), rest), ('/i', ['-m', 'unittest', '--home', 'x']))


@unittest.skipUnless(shutil.which('cmake') and shutil.which('c++') and shutil.which('setsid'), 'needs cmake, c++ and setsid')
class Levels(Folder):
    def test_every_model(self):
        """`bin/rapidtt levels` for a machine of a file, on a PC without cards. The runtime is this Python."""
        runtime(self.root/'runtime')
        path = put(self.root, 'm.json', json.dumps(dict(hosts=['localhost'], cards=2, gddr_gib=32, ram_gib=122)))
        for model in cli.models():
            with self.subTest(model):
                done = subprocess.run([sys.executable, '-B', '-c', 'import sys; from rapidtt import cli; cli.STATE = __import__("pathlib").Path(sys.argv[1]); '
                                       'cli.main(sys.argv[2:])', str(self.root/'logs'), 'levels', model, '--machine', str(path), '--home', str(self.root)],
                                      cwd=ROOT, capture_output=True, text=True, timeout=300)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                self.assertIn(f'{model} on local', done.stdout)


class Busy(Folder):
    def test_a_card_that_somebody_has_open(self):
        card = put(self.root, 'dev/1', '')
        holder = subprocess.Popen([sys.executable, '-c', 'import sys, time; f = open(sys.argv[1]); print(flush=True); time.sleep(60)', str(card)],
                                  stdout=subprocess.PIPE)
        self.addCleanup(holder.wait)
        self.addCleanup(holder.stdout.close)
        self.addCleanup(holder.kill)
        holder.stdout.readline()
        plan, machine = unittest.mock.Mock(ranks=[('localhost', [0, 1], None)]), unittest.mock.Mock(profile=dict(runtime='/none'))
        with patch.object(cli, 'DEVICES', str(self.root/'dev')):
            with self.assertRaisesRegex(SystemExit, rf'Nothing was started:\n  card 1: process {holder.pid} '):
                cli.check_free(plan, machine)
            holder.kill()
            holder.wait()
            cli.check_free(plan, machine)


def runtime(folder):
    """The runtime of bin/rapidtt, with this Python and its packages."""
    import numpy
    put(folder, 'python', f'#!/bin/sh\ncd "$(dirname "$0")"\n. ./env.sh\nexec {sys.executable} "$@"\n').chmod(0o755)
    put(folder, 'env.sh', 'export PYTHONPATH="$PWD:$PWD/packages" RAPIDTT_LIB="$PWD/lib/librapidtt.so" PYTHONDONTWRITEBYTECODE=1\n'
        f'rapid_python() {{ "{sys.executable}" "$@"; }}\n')
    put(folder, 'lib/empty', '')
    (folder/'py').mkdir()
    (folder/'packages').symlink_to(Path(numpy.__file__).resolve().parents[1])


class Python(Folder):
    def setUp(self):
        super().setUp()
        tree = self.root/'tree'
        for name in ('rapidtt', 'config', 'tools', 'tests'):
            shutil.copytree(ROOT/name, tree/name, ignore=shutil.ignore_patterns('__pycache__'))
        runtime(self.root/'runtime')
        self.enterContext(patch.object(cli, 'ROOT', tree))
        self.enterContext(patch.object(cli, 'STATE', self.root/'logs'))
        self.enterContext(patch.object(cli, 'probe', lambda host: seen(0)))
        self.enterContext(patch('tools.native.library', return_value=put(self.root, 'librapidtt.so', '')))
        self.enterContext(chdir(self.root))

    def python(self, code, *args):
        opts, rest = cli.arguments(['python', '--home', str(self.root), '-c', code, *args])
        self.assertEqual(cli.python(opts, rest), 0)

    def test_relative_texts_and_output(self):
        put(self.root, 'my texts/one.txt', 'hello')
        self.python('''from unittest.mock import patch
from rapidtt.spec import ACTIVE
from tools.convert import __main__, v41
assert ACTIVE['machine'] == 'local'
with patch('rapidtt.formats.deepseek_v41.Tokenizer') as tokenizer, patch.object(v41, 'run') as run:
    tokenizer.return_value.encode.side_effect = lambda s, **kw: list(s.encode())
    __main__.main()
    _, _, _, out, chunks, *_ = run.call_args.args
    out.write_bytes(bytes(chunks[0]))
''', MODEL, '--texts', 'my texts', '--out', 'my result')
        self.assertEqual((self.root/'my result').read_bytes(), b'hello')

    def test_converted_level_survives(self):
        self.enterContext(chdir(cli.ROOT))  # importing from the caller's tree would bypass the local machine profile
        self.python('''from pathlib import Path
from tools.convert import v41
from rapidtt.spec import ACTIVE
assert ACTIVE['machine'] == 'local'
name = ACTIVE['model']
v41.install(v41.profile(name, 'standard', Path(name)/'mine', dict(about=dict(release='test'), dense={}, draft={})))
''')
        self.assertEqual(cli.model_of(MODEL+':mine'), (MODEL, 'mine'))
        self.python('''from rapidtt.spec import CONFIG, MODEL, PRECISIONS, precision
level = precision.load(PRECISIONS/'mine.json', MODEL)
for part in ('attention.q_a', 'draft.experts'):
    assert (CONFIG/level.origin(part)).is_file()
''')


# What the test puts in front of bin/rapidtt: a host with four pretended cards, and the card files of this test.
DRIVER = '''import sys
from pathlib import Path
from rapidtt import cli
tree, home, cards = sys.argv[1:4]
cli.ROOT, cli.STATE, cli.DEVICES = Path(tree), Path(home)/'logs', cards
cli.probe = lambda host, root='': dict(cards=[0, 1, 2, 3], pcie={n: [5, 16] for n in range(4)}, types=dict.fromkeys(range(4), 'p150a'),
                                        iommu=dict.fromkeys(range(4), 'DMA-FQ'), closed=[], ram_gib=122, tt_smi=True)
cli.main([*sys.argv[4:], '--home', home])
'''
SHIM = '''"""Test shim: the real serve_worker on the toy engine."""
import runpy
import sys

from rapidtt.serve_worker_real import check           # noqa: F401  bin/rapidtt asks the real engine whether it can run

if __name__ == '__main__':
    argv = [a for flag, value in zip(sys.argv, [*sys.argv[1:], '']) for a in
            ((flag, value) if flag in ('--rank', '--control') else (flag,) if flag.startswith('--batch=') else ())]
    sys.argv[1:] = ['--toy', '--toy-delay', '0.002', *argv]
    runpy.run_module('rapidtt.serve_worker_real', run_name='__main__', alter_sys=True)
'''


def free_port():
    with socket.create_server(('127.0.0.1', 0)) as s:
        return s.getsockname()[1]


def living_in(folder):
    """The processes whose working directory is below a folder."""
    found = []
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            if os.readlink(f'/proc/{pid}/cwd').startswith(str(folder)):
                found.append(int(pid))
        except OSError:
            pass
    return found


@unittest.skipUnless(shutil.which('cmake') and shutil.which('c++') and shutil.which('setsid'), 'needs cmake, c++ and setsid')
class Served(unittest.TestCase):
    """`bin/rapidtt serve` of DeepSeek V4.1 on the four cards of one host: two ranks."""
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = release()
        cls.made = Path(tempfile.mkdtemp(prefix='rapidtt-cli-'))
        cls.addClassCleanup(shutil.rmtree, cls.made, ignore_errors=True)
        tree = cls.made/'tree'
        for name in ('rapidtt', 'config', 'tools', 'native'):
            shutil.copytree(ROOT/name, tree/name, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(ROOT/'CMakeLists.txt', tree)
        put(tree, 'tests/__init__.py', '')
        (tree/'rapidtt/serve_worker.py').rename(tree/'rapidtt/serve_worker_real.py')
        put(tree, 'rapidtt/serve_worker.py', SHIM)
        cls.tree = tree

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(dir=self.made))
        runtime(self.home/'runtime')
        (self.home/'releases').mkdir()
        (self.home/'releases'/MODEL).symlink_to(Path(self.tokenizer).resolve())
        self.cards = self.home/'dev'
        for n in range(4):
            put(self.cards, str(n), '')
        self.port = free_port()
        self.addCleanup(self.nothing_left)

    def nothing_left(self):
        left = living_in(self.home)
        for pid in left:
            os.kill(pid, signal.SIGKILL)
        self.assertEqual(left, [])

    def start(self):
        out = (self.home/'out').open('w+')
        self.addCleanup(out.close)
        server = subprocess.Popen([sys.executable, '-B', '-c', DRIVER, str(self.tree), str(self.home), str(self.cards), 'serve', MODEL,
                                   '--port', str(self.port)], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                  preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL))     # whoever runs the test may ignore it

        def end():
            if server.poll() is None:
                server.kill()
                server.wait()
        self.addCleanup(end)
        said = lambda: (self.home/'out').read_text()
        self.assertTrue(wait_until(lambda: 'ready: ' in said() or server.poll() is not None, 180, .2), said())
        self.assertIn(f'ready: http://127.0.0.1:{self.port}/v1  model DeepSeek-V4.1-Flash-1214', said())
        return server, said

    def ranks(self):
        found = {}
        for pid in living_in(self.home/'run'):
            argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            if b'--rank' in argv:
                found[int(argv[argv.index(b'--rank')+1])] = pid
        return found

    def ask(self):
        request = urllib.request.Request(f'http://127.0.0.1:{self.port}/v1/completions', b'{"prompt": [1, 2], "max_tokens": 3}',
                                         {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=60) as answer:
            return answer.status

    def test_too_much_asked_for(self):
        """An option that asks for more than there is room for is refused with what fits. The model could run, so nothing is said against it."""
        done = subprocess.run([sys.executable, '-B', '-c', DRIVER, str(self.tree), str(self.home), str(self.cards), 'serve', MODEL, '--port', str(self.port),
                               '--kv-pool', '999m'], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn('the maximum is', done.stdout)
        self.assertNotIn('cannot run here', done.stdout)

    def test_ctrl_c_and_a_closed_terminal(self):
        for way in (signal.SIGINT, signal.SIGHUP):
            with self.subTest(way.name):
                server, said = self.start()
                self.assertIn(f'version {__version__}, an alpha version', said())
                self.assertIn(f'{MODEL} (standard) on 4 cards', said())
                self.assertEqual((self.ask(), sorted(self.ranks())), (200, [0, 1]))
                server.send_signal(way)
                self.assertEqual(server.wait(120), 0, said())
                self.assertIn('stopped. The cards are free', said())
                self.assertEqual(living_in(self.home), [])
                self.assertEqual([p.name for p in (self.home/'run').glob('rapidtt-run-*')], [])

    def test_a_rank_that_dies(self):
        server, said = self.start()
        os.kill(self.ranks()[1], signal.SIGKILL)
        self.assertEqual(server.wait(180), 1, said())
        self.assertIn('the server ended by itself: rank 1', said())
        # The cards are tried in a fresh process, which cannot here: the line to type, and nothing is reset.
        self.assertIn('tt-smi -r 0 1 2 3', said())
        self.assertIn(f'logs: {self.home}/logs/', said())
        self.assertEqual(living_in(self.home), [])


if __name__ == '__main__':
    unittest.main()
