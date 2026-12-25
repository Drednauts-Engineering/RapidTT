"""Who has a card open (rapidtt/holders.py), with files in the place of the cards."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rapidtt.holders import holders


class Holders(unittest.TestCase):
    def test_who_has_which_card(self):
        with tempfile.TemporaryDirectory() as folder:
            for card in '01':
                Path(folder, card).touch()
            self.assertEqual(holders([0, 1], folder), [])
            with open(Path(folder, '0')):                       # this process is left out
                self.assertEqual(holders([0, 1], folder), [])
            code = f'import sys; f = open({folder!r}+"/1"); print(flush=True); sys.stdin.read()'
            with subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as other:
                other.stdout.readline()
                found = holders([0, 1], folder)
                self.assertEqual([(card, pid) for card, pid, _ in found], [(1, other.pid)])
                self.assertEqual(found[0][2], f'{sys.executable} -c {code}'[:100].strip())
                self.assertEqual(holders([0], folder), [])
                other.stdin.close()


if __name__ == '__main__':
    unittest.main()
