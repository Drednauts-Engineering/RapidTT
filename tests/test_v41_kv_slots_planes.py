"""The planes of the keys and values of a chunk have the rows of all slots. CPU only."""
import ast
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from rapidtt.v41 import kv_plan, chunk_attention, chunk_index
from rapidtt.v41.kv_plan import LONG_CONTEXT, plane_rows


class Slots(unittest.TestCase):
    def test_planes(self):
        """Every plane that the chunks ask for has the rows of all slots, or those of the page pool."""
        rows = {}
        for module in (chunk_attention, chunk_index):
            for n in ast.walk(ast.parse(Path(module.__file__).read_text())):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'cache':
                    plane, size = (ast.unparse(a) for a in n.args[:2])
                    rows.setdefault(re.match(r"f'(attn\.\w+)", plane)[1], set()).add(re.sub(r'\w+\.slots', 'slots', size))
        self.assertEqual(rows, {'attn.window': {'slots * 160'}, 'attn.partial': {'slots * 17'}, 'attn.keys': {'spec.key_rows'},
                                'attn.tiles': {'*spec.tiles_shape'}, 'attn.global': {'plane_rows(spec.capacity)'}})
        for capacity in (LONG_CONTEXT, LONG_CONTEXT//2):            # without a pool of pages, and with one slot
            self.assertEqual(plane_rows(capacity), capacity)

    def test_the_kernels_know_both_the_slots_and_their_length(self):
        for slots, context in ((8, 131072), (2, 524288)):
            with patch.multiple(kv_plan, SLOTS=slots, SLOT_CONTEXT=context):
                self.assertEqual(kv_plan.slot_defines(), {'RAPIDTT_SLOTS': str(slots), 'RAPIDTT_SLOT_CONTEXT': str(context)})


if __name__ == '__main__':
    unittest.main()
