"""The converted dense pages: which rank reads a file, its checksum and size, and layers that keep the official weights."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from rapidtt.v41 import dense_pages
from rapidtt.spec import CONFIG, PRECISION

OA = 'blk.0.attn_output_a.weight'


class Loader(TestCase):
    def test_ownership_hash_and_override(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            layers = json.loads((CONFIG/'dense_pages.json').read_text())['layers']
            cfg = {'official':'r','directory':str(root),'layers':layers}
            name = root/'L00.oa.4.bin'
            name.write_bytes(bytes([1])*4608)
            cfg['layers']['0']['oa.4'] = sha256(name.read_bytes()).hexdigest()
            head = root/'L39.head.8.bin'
            head.write_bytes(bytes([2])*8704)
            cfg['layers']['39']['head.8'] = sha256(head.read_bytes()).hexdigest()
            (root/'dense_pages.json').write_text(json.dumps(cfg))
            value,source = dict(PRECISION.value),dict(PRECISION.source)
            every = range(40)
            for part,b8 in (('attention.output_a',[1]),('attention.q_b',[0]),('shared.gate',every),('shared.up',every)):
                value[part] = tuple('bfp8' if l in b8 else 'bfp4' for l in every)
                source[part] = tuple('official' if l in b8 else 'dense_pages.json' for l in every)
            with (patch.object(dense_pages,'CONFIG',root),
                  patch.object(dense_pages,'PRECISION',replace(PRECISION,value=value,source=source))):
                store = dense_pages.Store(0,NS(revision='r'))
                bits,pages = store.get(OA,32,256)
                self.assertEqual((bits,pages.strides),(4,(4608,4)))
                owner = dense_pages.Store(1,NS(revision='r'))
                bits,pages = owner.get('output.weight',32,256)
                self.assertEqual((bits,pages.strides),(8,(8704,4)))
                self.assertEqual(store.get(OA.replace('.0.','.1.'),32,256),(8,None))
                for key in ('ffn_gate_shexp','ffn_up_shexp','attn_q_b'):
                    self.assertEqual(store.get(f'blk.0.{key}.weight',32,256),(8,None))
                with self.assertRaisesRegex(ValueError,'owner'):
                    store.get(OA.replace('.0.','.20.'),32,256)
                with self.assertRaisesRegex(ValueError,'4608 bytes instead of 13824'):
                    store.get(OA,32,512)
                name.write_bytes(bytes(4608))
                with self.assertRaisesRegex(ValueError,'SHA256'):
                    store.get(OA,32,256)
