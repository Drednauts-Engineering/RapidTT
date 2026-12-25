"""How chunk_matrix divides its circular buffers for the matrices of the prefill's front."""
import unittest

from rapidtt.v41 import chunk_matrix, weight_stream

# (K tiles per weight chunk, chunk slots). Both NoCs fill the rings.
SLOTS = [('Qa', weight_stream.QKV[0], 8, (32, 3)), ('Qb', (8192, 1280, 1, weight_stream.SECOND), 4, (40, 4)),
         ('Oa', weight_stream.OA_SLICE, 4, (64, 4)), ('Ob', (1280, 8192, 1, weight_stream.SECOND), 4, (64, 4)),
         ('GU', weight_stream.EXPERT[0], 4, (80, 3)), ('Down', weight_stream.EXPERT[1], 4, (72, 4)),
         ('compressor', (1024, 5120, 1, weight_stream.LINEAR), 16, (32, 2))]


class Host(unittest.TestCase):
    def test_slots(self):
        for name, dims, bits, want in SLOTS:
            n, k, groups, mode = dims
            g = chunk_matrix.geometry(dims, bits)
            # With the arguments chunk_matrix.dense() passes, so these are the slots a program really gets.
            got = chunk_matrix.weight_slots(k, bits, g['MATRIX_R'], mode in (weight_stream.GATE, weight_stream.GROUPED), mode == weight_stream.QUERY, 0,
                                         mode, g['MATRIX_N'], chunk_matrix._use_ksplit(dims, bits), False)
            self.assertEqual(got, want, name)


if __name__ == '__main__':
    unittest.main()
