"""tools/fast_cpu_test.py: the tests run with the description that they are for, whatever machine somebody has put into config/active.json."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import fast_cpu_test        # noqa: E402


class Description(unittest.TestCase):
    def run_in(self, hosts=2, cards=2, **active):
        """The tree where the tests run, for one with this machine and this config/active.json, and what was asked of layout.copy()."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root/'config/machines').mkdir(parents=True)
        (root/'config/machines/mine.json').write_text(json.dumps(dict(hosts=['x']*hosts, cards=cards)))
        (root/'config/active.json').write_text(json.dumps(fast_cpu_test.WHOLE | dict(machine='mine') | active))
        with mock.patch.object(fast_cpu_test.layout, 'copy', side_effect=lambda *a, **k: ('copy', a, k)) as copy, contextlib.redirect_stdout(io.StringIO()) as said:
            where = fast_cpu_test.as_it_comes(root)
        self.assertEqual(bool(said.getvalue()), copy.called)
        return where if copy.called else where == root

    def test_two_hosts_with_two_cards(self):
        self.assertIs(self.run_in(), True)

    def test_another_machine_model_or_layout(self):
        for has in dict(hosts=1, cards=1), dict(model='qwen4-35b-a3b'), dict(precision='high'), dict(layout='1x2'):
            with self.subTest(**has):
                _, (cards, to), chosen = self.run_in(**has)
                self.assertEqual((cards, to.parts[-3:]), ('2x2', ('build', 'layout', 'tests')))
                self.assertEqual(chosen, dict(fast_cpu_test.WHOLE, machine='example-2x2'))

    def test_the_example_is_there(self):
        machine = json.loads((ROOT/'config/machines/example-2x2.json').read_text())
        self.assertEqual((len(machine['hosts']), machine['cards']), (2, 2))


if __name__ == '__main__':
    unittest.main()
