"""Letters to the cards and their answers (nn/mail.py): whether all of it arrives, and how long the host takes for a step with them and with the ways of
TT-NN. Simulated cards cannot reach the memory of the host. They have the ways of TT-NN for both.

    bin/rapidtt python -m tests.on_cards tests.test_nn_mail                                          # muse-glimmer-1.5 in config/active.json"""
import json
import os
from threading import Thread
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import mail
from rapidtt.nn.cards import Cards
from rapidtt.nn.engine import Program
from rapidtt.nn.mail import Usual
from tests.on_cards import cards

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ


class Failed(unittest.TestCase):
    """Without cards: the host fails when a program waits for its parcel, and then the cards are closed. The memory that their cores look at goes last."""
    def close(self, deaf=False):
        """What happens to two cards, in this order. deaf: the core does not see what the host writes, as if the card stood still."""
        told, driver = [], NS()
        for name in 'device_open', 'pin_pages', 'noc_write32', 'unpin_pages', 'device_close':
            setattr(driver, f'tt_{name}', lambda *args, name=name: told.append((name, *args)) or 0)
        c = Cards.__new__(Cards)
        c.grid, c.ahead, c.hosts = NS(x=11, y=10), None, 1

        def shut(mesh):
            """As TT-Metal does it: it waits for the programs, and gives up."""
            core.join(.5)
            told.append(('close_mesh', core.is_alive()))
            if core.is_alive():
                raise RuntimeError('device timeout')
        c.tt = NS(CoreCoord=lambda x, y: NS(x=x, y=y), close_mesh_device=shut)
        c.mesh = NS(get_device_ids=lambda: [0, 1], worker_core_from_logical_core=lambda core: NS(x=core.x+1, y=core.y+2))
        with patch.multiple(mail, _driver=lambda tt: driver, device_file=lambda tt, chip: f'card {chip}', whole=lambda *_: None):
            c.mail = mail.Mail(c)
        parcel, letter = c.mail.parcel(2, 64), NS(number=8)         # the last one that was written was for letter 7
        parcel.put([np.zeros(128, 'u1')], 7)
        line, end = parcel.places[1][1], []

        def wait():                                     # kernels/nn_parcel.cpp
            while not end and (deaf or (int(line[-1])-letter.number) % (1 << 32) >= 1 << 31):
                time.sleep(.001)
        core = Thread(target=wait, daemon=True)
        core.start()
        try:
            c.close()
        finally:
            end.append(1)
            self.told = [name for name, *_ in told]
            self.held = {(x, y) for name, *args in told if name == 'noc_write32' for _, x, y, _, what in [args] if what == mail.ALL}

    def test_who_waits_is_let_go(self):
        self.close()
        self.assertEqual(self.told[4:], ['close_mesh', 'unpin_pages', 'device_close', 'unpin_pages', 'device_close'])

    def test_a_card_that_stands_still(self):
        """All cores of the grid are held, and those of the dispatcher, before the memory goes."""
        with self.assertRaisesRegex(RuntimeError, 'device timeout'):
            self.close(deaf=True)
        self.assertEqual(self.told[4:], ['close_mesh', *['noc_write32']*240, 'unpin_pages', 'device_close', 'unpin_pages', 'device_close'])
        self.assertEqual(self.held, {(x+1, y+2) for x in range(12) for y in range(10)})


class Mail(unittest.TestCase):
    def setUp(self):
        self.cards = c = cards(trace_bytes=32 << 20)
        self.addCleanup(c.close)

    def ready(self, program, letter, words):
        letter.write(np.zeros(words, '<u4'))
        program.compile()
        program.record()
        self.addCleanup(program.close)

    def test_echo(self):
        """What the host writes comes back from the tables of the first core and the last one: small letters and large ones, more often than a byte can
        count. The cards of a host get different ones."""
        c, tt, rng = self.cards, self.cards.tt, np.random.default_rng(1)
        for words, rounds in (32, 20000), (1024, 5000), (6000, 2000), (16384, 1000):            # the last one: all that fits into a page of an answer
            with self.subTest(words=words):
                letter, rounds = c.mail.letter(words), 3 if SIMULATED else rounds

                def look():
                    letter.land()
                    return tuple(tt.slice(letter.table, [i, 0], [i+1, words], memory_config=tt.DRAM_MEMORY_CONFIG) for i in (0, 109))
                program, wrong = Program(c, look), 0
                self.ready(program, letter, words)
                begin = time.monotonic()
                for _ in range(rounds):
                    mine = [rng.integers(0, 1 << 32, words, '<u4') for _ in range(c.per_host)]
                    letter.write(*mine)
                    program.replay()
                    wrong += sum((part[i][0] != mine[i]).any() for part in program.read() for i in range(c.per_host))
                print(f'{words} words, {rounds} times: {wrong} wrong, {1e6*(time.monotonic()-begin)/rounds:.0f} us', flush=True)
                self.assertEqual(wrong, 0)

    @unittest.skipIf(SIMULATED, 'they do not wait')
    def test_nobody_writes_the_parcel(self):
        """The host fails between a letter and its parcel. Without release() the program would never end, and the cards could not be closed."""
        c, tt, bytes = self.cards, self.cards.tt, np.arange(4*4096, dtype='<u1')
        letter, parcel, x = c.mail.letter(32), c.mail.parcel(4, 4096), c.put(np.zeros((4, 1024), '<u4'), c.tt.uint32, layout=c.tt.ROW_MAJOR_LAYOUT)

        def look():
            letter.land()
            parcel.land(letter, x)
            return tt.slice(letter.table, [0, 0], [1, 32], memory_config=tt.DRAM_MEMORY_CONFIG),

        def write():
            letter.write(np.arange(32, dtype='<u4'))
            parcel.write(letter, bytes)
        program = Program(c, look)
        write()
        program.compile()
        program.record()
        self.addCleanup(program.close)
        write()
        program.replay()
        program.read()
        letter.write(np.arange(32, dtype='<u4'))
        program.replay()
        with patch.object(mail, 'PATIENCE', .2), self.assertRaises(TimeoutError):
            program.read()
        begin = time.monotonic()
        c.mail.release()
        program.read()
        print(f'the program has ended {1e3*(time.monotonic()-begin):.1f} ms after release()', flush=True)

    @unittest.skipIf(SIMULATED, 'their time says nothing')
    def test_times(self):
        """From the moment when the host has the words until it has the answer, on top of the program itself. matmuls: how long that takes."""
        c, tt, words = self.cards, self.cards.tt, np.arange(240, dtype='<u4')
        x = c.put(np.random.default_rng(0).standard_normal((1, 1, 2048, 2048), 'f'), tt.bfloat8_b)
        for matmuls in 0, 1, 10:
            for name, mail in ('mail', c.mail), ('tt-nn', Usual(c)):
                letter = mail.letter(240)

                def work(first=letter.land):
                    first()
                    y = x
                    for _ in range(matmuls):
                        y = tt.matmul(y, x)
                    return tuple(tt.slice(letter.table, [0, 0], [1, n], memory_config=tt.DRAM_MEMORY_CONFIG) for n in (32, 128, 240))
                program = Program(c, work)
                if name != 'mail':                          # its answer in the usual way, too
                    real, c.mail = c.mail, mail
                try:
                    self.ready(program, letter, 240)
                finally:
                    if name != 'mail':
                        c.mail = real

                def way():
                    begin = time.perf_counter_ns()
                    letter.write(words)
                    program.replay()
                    program.read()
                    return (time.perf_counter_ns()-begin)/1e3
                us = np.array([way() for _ in range(600 if matmuls < 10 else 200)][100:])
                a, b, d = np.percentile(us, (10, 50, 90))
                print(f'MAIL {json.dumps(dict(matmuls=matmuls, way=name, p10=round(a, 1), p50=round(b, 1), p90=round(d, 1)))}', flush=True)
