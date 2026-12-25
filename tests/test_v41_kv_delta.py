"""v41_kv_delta.cpp, which writes new keys and values into the windows: one slot and several of them, and the windows that the panels of a block
keep. CPU only."""
import re
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rapidtt.v41 import parallel

KERNELS = Path(__file__).resolve().parents[1]/'rapidtt/kernels'


def unguarded(src, name='RAPIDTT_SLOT'):
    """Code lines that use a slot define outside of a preprocessor branch that requires one."""
    branches, bad = [], []                       # per open #if: (this branch, its #else) requires the define
    for number, line in enumerate(src.splitlines(), 1):
        directive = re.match(r'\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)', line)
        if directive:
            kind, condition = directive.groups()
            negative = kind == 'ifndef' or '!' in condition
            state = name in condition and not negative, name in condition and negative
            if kind == 'endif':
                branches.pop()
            elif kind == 'else':
                branches[-1] = branches[-1][1], False
            elif kind == 'elif':
                branches[-1] = state
            else:
                branches.append(state)
        elif name in line.split('//')[0] and not any(now for now, _ in branches):
            bad.append((number, line.strip()))
    return bad


class Windows(unittest.TestCase):
    def test_one_slot(self):
        """Without the defines of the slots the kernel is that of a single slot: no line uses them outside of their guards."""
        src = (KERNELS/'v41_kv_delta.cpp').read_text()
        self.assertGreater(src.count('RAPIDTT_SLOT_CONTEXT'), 5)
        self.assertEqual(unguarded(src), [])


    def test_window_holds_of_a_block(self):
        g, box = Mock(), object()
        ctrl, packet, window, holds, coeffs = (object() for _ in range(5))
        with patch('rapidtt.v41.chunk_matrix.mailbox', return_value=box), patch.object(parallel, '_batch_delta_config', return_value={}):
            parallel.delta_hold_batch(g, ctrl, packet, window, holds, coeffs, panels=16, panel_pages=72)
        name, tensors, args = g.op.call_args.args
        self.assertEqual((name, tensors, args), ('v41_kv_delta', [ctrl, packet, window, coeffs, holds, box], [0, 72, 16]))
        # The 4 KiB control table and 17 windows of 2 KiB. 160 window slots and 32 rows per panel.
        self.assertEqual((g.op.call_args.kwargs['scratch'], g.op.call_args.kwargs['work']), (4096 + 17*2048, 160 + 16*32))


if __name__ == '__main__':
    unittest.main()
