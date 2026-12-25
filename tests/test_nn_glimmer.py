"""Muse Glimmer 1.5 on the cards (rapidtt/nets/glimmer.py), with small random models: against NumPy (nn_glimmer.py), and that against the
official code where there is PyTorch."""
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from rapidtt.link import Alone
from rapidtt.engine import Sequence
from rapidtt.nets.glimmer import Glimmer
from rapidtt.nn.engine import Chunks, StepEngine
from rapidtt.nn.link import MeshLink
from rapidtt.nn.weights import Weights
from tests import nn_glimmer as ours
from tests.on_cards import cards, soil

try:
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as official
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch and transformers')
class Official(unittest.TestCase):
    """nn_glimmer.py computes what the release computes."""
    def test_logits(self):
        m = ours.small(window=20, vocab=300)
        w, mixer = ours.weights(m), m.layers[0].mixer
        text = dict(hidden_size=m.hidden, vocab_size=m.vocab, num_hidden_layers=m.depth, intermediate_size=m.layers[0].ffn.inner,
                    num_attention_heads=mixer.heads, num_key_value_heads=mixer.kv_heads, head_dim=mixer.head_dim,
                    sliding_window=mixer.window, qk_scale_factor=mixer.norm.queries, rms_norm_eps=m.norm_eps,
                    post_norm_eps=m.layers[0].residual.post_eps, output_multiplier=m.softcap.scale, final_logit_softcapping=m.softcap.limit,
                    layer_types=['sliding_attention' if l.mixer.window else 'full_attention' for l in m.layers],
                    layer_rope_theta=[float(l.mixer.rope.theta) if l.mixer.rope else 0 for l in m.layers],
                    rope_parameters=dict(rope_type='default', rope_theta=float(mixer.rope.theta)),
                    bos_token_id=0, eos_token_id=1, pad_token_id=2)
        vision = dict(num_hidden_layers=1, hidden_size=32, intermediate_size=32, num_attention_heads=2)
        net = official.MuseGlimmerForConditionalGeneration(official.MuseGlimmerConfig(
            text_config=text, vision_config=vision, projector_hidden_size=32, out_hidden_size=128)).double().eval()
        names = {'mixer.q': 'self_attn.q_proj', 'mixer.k': 'self_attn.k_proj', 'mixer.v': 'self_attn.v_proj', 'mixer.gate': 'self_attn.gate_proj',
                 'mixer.out': 'self_attn.o_proj', 'ffn.gate': 'mlp.gate_proj', 'ffn.up': 'mlp.up_proj', 'ffn.down': 'mlp.down_proj'}
        norms = 'input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'
        state = {'embed_tokens.weight': w['embed']*w['embed_rms'].T, 'norm.weight': w['norm'][0]}
        for l in range(m.depth):
            state.update({f'layers.{l}.{theirs}.weight': w[f'layers.{l}.{mine}'].T for mine, theirs in names.items()})
            state.update({f'layers.{l}.{name}.weight': w[f'layers.{l}.norms'][i]-1 for i, name in enumerate(norms)})
        self.assertEqual(net.model.language_model.load_state_dict({k: torch.tensor(a) for k, a in state.items()}, strict=False).missing_keys, [])
        net.lm_head.weight.data = torch.tensor(w['head'].T).double()
        tokens = np.random.default_rng(1).integers(0, m.vocab, 90)
        with torch.no_grad():
            want = net(input_ids=torch.tensor(tokens[None])).logits[0].numpy()
        got = ours.forward(m, {k: a.astype(float) for k, a in w.items()}, tokens)
        self.assertGreater(np.abs(want).max(), 10, 'the softcap makes no difference')
        np.testing.assert_allclose(got, want, atol=1e-4)           # the official norms are in FP32
        off = ours.forward(ours.small(window=21, vocab=300), w, tokens)
        self.assertGreater(np.abs(off-want).max(), 1e-2, 'one position more in the window makes no difference')

    def test_drafts(self):
        from types import SimpleNamespace
        from tests.reference import glimmer, glimmer_dflash
        m = ours.small(window=20, vocab=300, draft=2)
        w, d, mixer, after = ours.weights(m), m.draft, m.draft.layers[0].mixer, []

        class Weights(dict):
            """Of a release, from ours."""
            def raw(self, name):
                return torch.tensor(self[name])
            __call__ = raw
        target = Weights({'model.language_model.embed_tokens.weight': w['embed']*w['embed_rms'].T, 'lm_head.weight': w['head'].T})
        target.config, draft = None, Weights()
        draft.config = SimpleNamespace(dim=m.hidden, head=mixer.head_dim, layers=len(d.layers), eps=m.norm_eps, theta=mixer.rope.theta,
                                       mask=d.noise_token, window=mixer.window, block=d.block+1, group=d.group, candidates=d.candidates)
        names = {'into': 'fc', 'into_norm': 'hidden_norm', 'norm': 'norm', 'hidden': 'candidate_selector.hidden_projection'}
        for l in range(len(d.layers)):
            names.update({f'{l}.{mine}': f'layers.{l}.{theirs}' for mine, theirs in {
                'mixer.q': 'self_attn.q_proj', 'mixer.k': 'self_attn.k_proj', 'mixer.v': 'self_attn.v_proj', 'mixer.out': 'self_attn.o_proj',
                'mixer_conv.kernel': 'attention_conv.kernel_projection', 'ffn_conv.kernel': 'mlp_conv.kernel_projection',
                'ffn.gate': 'mlp.gate_proj', 'ffn.up': 'mlp.up_proj', 'ffn.down': 'mlp.down_proj'}.items()})
            for mine, theirs in dict(norms=('input_layernorm', 'post_attention_layernorm'),
                                     **{'mixer.norms': ('self_attn.q_norm', 'self_attn.k_norm')}).items():
                draft.update({f'layers.{l}.{name}.weight': row for name, row in zip(theirs, w[f'draft.{l}.{mine}'])})
            for mine, theirs in ('mixer', 'attention'), ('ffn', 'mlp'):
                draft[f'layers.{l}.{theirs}_conv.base_kernel'] = w[f'draft.{l}.{mine}_conv.base'].reshape(2, 2, -1)
        for mine, theirs in names.items():
            draft[theirs+'.weight'] = w['draft.'+mine].T if len(w['draft.'+mine]) > 1 else w['draft.'+mine][0]
        for mine, theirs in dict(before='predecessor', after='successor').items():
            draft[f'candidate_selector.{theirs}_codebook'] = w['draft.'+mine]
        theirs = glimmer_dflash.Drafter(draft, glimmer.Model(target))
        tokens = np.random.default_rng(1).integers(0, m.vocab, 60)
        ours.forward(m, w, tokens, after=after)
        residuals = [after[i] for i in d.taps]
        kept = theirs.context([torch.tensor(x) for x in residuals])
        ahead = ours.context(m, w, [x[:50] for x in residuals])
        seen = [tuple(map(np.concatenate, zip(*parts))) for parts in zip(ahead, ours.context(m, w, [x[50:] for x in residuals], 50))]
        differ = []
        for position, rows in (59, 16), (7, 16), (21, 4):
            got, want = ours.block(m, w, 5, position, seen, rows), theirs.rows([5], [position], [kept], rows)[0].numpy()
            np.testing.assert_allclose(got, want, atol=1e-4)
            drafts = ours.drafts(m, w, 5, position, seen, rows)
            self.assertEqual(drafts.tolist(), theirs([5], [position], [kept], rows)[0].tolist())
            differ.append((drafts != (got[1:] @ w['head']).argmax(-1)).sum())
        self.assertTrue(sum(differ), 'the pairs make no difference')
        print(f'the pairs have changed {[*map(int, differ)]} drafts of blocks of 16, 16 and 4 rows', flush=True)


def link(c):
    return MeshLink(c, None, None) if c.hosts > 1 else Alone()


def size(rows):
    return np.sqrt(np.square(rows, dtype=float).mean(-1))


class Small(unittest.TestCase):
    """A small model in the engine, which records its graph and replays it."""
    shape = {}                      # of the graph: what it records
    stride = 1                      # layers of a chunk between two places where others can have a step: few, so that a small model has some
    draft = 0                       # layers of its draft model
    inner = None                    # numbers of the feed-forward part that a card has: None: 1,024 on all of them
    most = 3                        # so much more than the rounding of the KV to BFP8 may the answers be off
    whole = False                   # whether every card has all matrices for chunks

    def setUp(self):
        self.cards = c = cards(trace_bytes=128 << 20)
        self.addCleanup(c.close)
        self.model = m = ours.small(draft=self.draft, inner=self.inner*c.n if self.inner else 1024)
        if self.whole and c.n == 1:
            self.skipTest('one card')
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        self.weights = ours.write(folder, ours.weights(m))
        net, start = type('Small', (Glimmer,), dict(model=m, vocab=m.vocab, context=m.context, stride=self.stride, whole=self.whole, **self.shape)), time.monotonic()
        self.engine = StepEngine(c, link(c), net, Weights(folder), slots=8, pool_tokens=12*4096)
        self.addCleanup(self.engine.close)
        print(f'{c.n} cards: {len(self.engine.programs)} programs in {time.monotonic()-start:.1f} s', flush=True)

    def reserve(self, n):
        sequences = [Sequence() for _ in range(n)]
        self.engine.reserve(sequences)
        return sequences

    def run_rows(self, sequences, chunks, **how):
        e = self.engine
        for s, chunk in zip(sequences, chunks):
            e.paged_kv.allocate_for_slot(e.slots[s], len(s.tokens)+len(chunk))
        return e.run(sequences, [list(map(int, chunk)) for chunk in chunks], **how)

    def read(self, s, text, fill, between=lambda: None):
        """The next `fill` rows of a text in a chunk. between: called at every yield within it."""
        e, first, parts = self.engine, len(s.tokens), 0
        e.paged_kv.allocate_for_slot(e.slots[s], first+fill)
        for ms in Chunks(e).run_chunk(text.tolist(), first, fill, slot=e.slots[s]):
            self.assertGreater(ms, 0)
            if parts:
                between()
            parts += 1
        s.tokens.extend(text[first:first+fill].tolist())
        print(f'a chunk of {fill} rows from {first} on, in {parts} parts', flush=True)

    def check(self, sequences, chunks, forward=None):
        """Run a step. The rows may be as far from exact ones as the rounding of the KV to BFP8 can take them, for the card rounds it too, and
        its attention has 10 bits of a score, which is about as much. So the limit is three times what the rounding alone does, if there are no chunks."""
        got = self.run_rows(sequences, chunks, predict=True, full=True)
        forward = forward or (lambda s, hold: ours.forward(self.model, self.weights, np.array(s.tokens), hold=hold))
        exact, held = (np.concatenate([forward(s, hold)[len(s.tokens)-len(chunk):len(s.tokens)] for s, chunk in zip(sequences, chunks)])
                       for hold in (lambda a: a, ours.bfp8))
        off, noise = (float(size(size(a-exact)/size(exact))) for a in (got, held))
        print(f'{len(got)} rows: off by {off:.3f}, the KV in BFP8 by {noise:.3f}, same choice {(got.argmax(-1) == exact.argmax(-1)).mean():.2f}', flush=True)
        self.assertLess(off, self.most*noise)
        best = exact.max(-1)-exact[np.arange(len(got)), self.engine.last_ids]
        self.assertLess(best.max(), 3*2**.5*off*size(exact).max(), 'the token is not one of the best')      # three times what two logits are off
        return got

    def fill(self, s, tokens, kv):
        """As if the sequence had these tokens: write their keys and values, [rows, heads, dim] for every layer."""
        e, c, slot, n = self.engine, self.cards, self.engine.slots[s], len(tokens)
        s.tokens.extend(map(int, tokens))
        pages = np.array(e.paged_kv.allocate_for_slot(slot, n))
        for l, layer in enumerate(self.model.layers):
            for name, a in zip(('keys', 'values'), kv[l]):
                plane = e.storage.planes[f'{name}.{l}'].tensor
                places, _, length, dim = plane.shape
                rows = np.arange(max(0, n-length), n) if layer.mixer.window else np.arange(n)
                whole = np.zeros((places, a.shape[1], length, dim), 'f')
                whole[slot if layer.mixer.window else pages[rows//length], :, rows % length] = a[rows]
                heads = [i*a.shape[1]//c.n for i in range(c.n)] if c.n > 1 else slice(None)
                c.tt.copy(c.put(whole[:, heads], c.tt.bfloat8_b, split=1), plane)

    def release(self, s):
        self.engine.paged_kv.free_slot(self.engine.slots[s])
        self.engine.retire([s])


class Steps(Small):
    """Rows of all kinds in steps. On several cards a core has three columns of the gate and its operand, as that of the release has on four: a pair of
    them is on two cores (nn/dense.py)."""
    shape, inner = dict(widths=(8, 32), chunks=()), 1920

    def test_rows(self):
        m, w, rng = self.model, self.weights, np.random.default_rng(1)
        self.assertEqual({layer.up.columns for layer in self.engine.net.layers}, {2 if self.cards.n == 1 else 3})

        def some(n):
            return rng.integers(0, m.vocab, n)
        # Where the window begins to move, and where the ring and the second page begin. Some rows would change with the window.
        text, kv = some(4140), []
        inside, outside = (2047, 2050, 2060, 4093, 4096, 4099, 4110), (2049, 2053, 4095, 4098, 4105)
        for row in sorted((*inside, *outside), reverse=True):       # some of the later ones change the tokens of earlier ones
            ours.plant(m, w, text, row, row-2047-(row in outside))
        exact, held = ours.forward(m, w, text, kv), ours.forward(m, w, text, hold=ours.bfp8)
        for start in 2040, 4090:
            long, = self.reserve(1)
            self.fill(long, text[:start], kv)
            got = self.check([long], [text[start:start+32]], lambda s, hold: held if hold is ours.bfp8 else exact)
            for window, rows in (2047, inside), (2049, outside):
                other = ours.forward(ours.small(window=window), w, text)
                for row in (r for r in rows if start <= r < start+32):
                    right, wrong = (size(got[row-start]-a[row])/size(exact[row]) for a in (exact, other))
                    print(f'row {row}: {right:.3f} from the right one, {wrong:.3f} from one with a window of {window}')
                    self.assertLess(3*right, wrong)
            self.release(long)
        # Rows of one text, taken back and written again, then beside those of others
        one, = self.reserve(1)
        self.check([one], [some(13)])
        del one.tokens[8:]
        self.check([one], [some(3)])
        many = [one, *self.reserve(7)]
        self.run_rows(many[1:], [some(1+i % 4) for i in range(7)], predict=False)
        self.check(many, [some(1) for _ in many])
        self.check(many[2:5], [some(9), some(1), some(14)])


class Prompts(Small):
    """Chunks, and steps behind them and in between."""
    # The attention of a chunk leaves the lower bits of keys and values out. A model of its formats says that they are off by 2.4 times what BFP8 does
    # then. All other roundings make 2.3 times (2.7 with all bits, where the model has 1.45). That is 3.3 times together, and here a fifth more.
    shape, most = dict(widths=(32,), chunks=(256, 1024)), 4

    def kept(self, s, kv, rounded):
        """The keys and values of a sequence are those of the reference [(k, v) of every layer]. The limit is that of check(), for every layer.
        rounded: where the attention sees them in BFP8."""
        e, c, slot, n = self.engine, self.cards, self.engine.slots[s], len(s.tokens)
        pages, worst = np.array(e.paged_kv.pages_of(slot)), 0
        for l, layer in enumerate(self.model.layers):
            for name, want, held in zip(('keys', 'values'), kv[l], rounded[l]):
                # The cards of this host: each has one head or both, and of four cards two have the same one
                for card, got in enumerate(c.read(e.storage.planes[f'{name}.{l}'].tensor), c.first):
                    rows = np.arange(max(0, n-got.shape[2]), n) if layer.mixer.window else np.arange(n)
                    mine = got[slot if layer.mixer.window else pages[rows//got.shape[2]], :, rows % got.shape[2]]
                    head = card*want.shape[1]//c.n
                    right, near = (a[rows, head:head+got.shape[1]].reshape(len(rows), -1) for a in (want, held))
                    off, noise = (size(a-right)/size(right) for a in (mine.reshape(len(rows), -1), near))
                    worst = max(worst, size(off)/size(noise))
                    self.assertLess(size(off), self.most*size(noise), (name, l, card))
                    self.assertLess(off.max(), (self.most+1)*noise.max(), (name, l, card, rows[off.argmax()]))
        print(f'{n} rows of keys and values: off by {worst:.2f} times what BFP8 does, where it is the most', flush=True)

    def test_chunks(self):
        m, w, rng, e = self.model, self.weights, np.random.default_rng(1), self.engine
        long, other, short = self.reserve(3)
        texts = {s: rng.integers(0, m.vocab, n) for s, n in ((long, 4480), (other, 1300), (short, 400))}
        kv, held, sums = {s: [] for s in texts}, {s: [] for s in texts}, {}
        for s, text in texts.items():
            sums[s] = ours.forward(m, w, text, kv[s]), ours.forward(m, w, text, held[s], hold=ours.bfp8)

        def step(s, n):
            """The next n rows, compared."""
            at = len(s.tokens)
            self.check([s], [texts[s][at:at+n]], lambda s, hold: sums[s][hold is ours.bfp8])

        def chunk(s, fill):
            """The next rows. Whenever it yields another sequence takes a step."""
            self.read(s, texts[s], fill, lambda: self.run_rows([short], [texts[short][len(short.tokens):][:3]], predict=False))
        # The window of the long one is full, and its last chunk goes over the end of the ring, and of a page that has no neighbour. The blocks
        # have 384 rows. Where a chunk does not begin at a multiple of that, some rows are computed again.
        self.fill(long, texts[long][:2688], kv[long])
        chunk(other, 600)
        chunk(long, 1024)
        step(other, 32)
        e.run([other], [texts[other][632:640].tolist()], False)
        chunk(long, 600)
        self.run_rows([other], [texts[other][640:672]], predict=False)
        chunk(other, 500)
        for s, n in (long, 32), (other, 20), (short, 9):
            step(s, n)
            self.kept(s, kv[s], held[s])
        self.run_rows([other], [texts[other][1192:1216]], predict=False)
        chunk(other, 60)
        step(other, 7)


class Apart(Prompts):
    whole = True


class Drafts(Small):
    shape, draft, stride = dict(widths=(8, 32), chunks=(256,)), 2, 2

    def test_blocks(self):
        """For one text and for several at once: the best words of every row, and the walk through them. Two texts are read in chunks."""
        m, w, e, rng, d = self.model, self.weights, self.engine, np.random.default_rng(3), self.model.draft
        texts = [rng.integers(0, m.vocab, n) for n in (70, 9, 40, 33, 1, 64, 32, 50)]
        sequences = self.reserve(len(texts))
        self.run_rows(sequences[:1], [rng.integers(0, m.vocab, 5)], predict=False)         # taken back, and written over
        del sequences[0].tokens[2:]
        texts[0][:2] = sequences[0].tokens
        chunks = len(texts)-3, len(texts)-1
        for i in chunks:
            self.read(sequences[i], texts[i], len(texts[i]))
        for at in range(4, 73, 4):
            some = [(s, text[len(s.tokens):at]) for s, text in zip(sequences, texts) if len(s.tokens) < min(len(text), at)]
            self.run_rows([s for s, _ in some], [chunk for _, chunk in some], predict=False)
        seen, formats = [[], []], (lambda a: a, ours.bfp8)          # exact, and with the KV and what goes into products in BFP8, as on the cards
        for kept, some in zip(seen, formats):
            for text in texts:
                after = []
                ours.forward(m, w, text, after=after, hold=some, line=some)
                kept.append(ours.context(m, w, [after[i] for i in d.taps], hold=some))
        next, alike = [int(t) for t in rng.integers(0, m.vocab, len(texts))], []
        for k, depth in ((k, depth) for k, depths in e.depths.items() for depth in depths):
            entries = [(e.slots[s], len(text), token) for s, text, token in zip(sequences, texts, next)][:k]
            got = e.draft_multi(entries, depth)
            words, logits, gates = (parts[0].reshape(-1, depth+1, parts[0].shape[-1])[:, 1:] for parts in e.programs[k, 'draft', depth].read())
            gates = (gates.astype('<u4') << 16).view('<f4')[..., :d.rank]
            for i, (_, position, token) in enumerate(entries):
                exact, held = (ours.block(m, w, token, position, kept[i], depth+1, line=some)[1:] for kept, some in zip(seen, formats))
                want = exact @ w['head']
                noise = max(float(size(size((held-exact) @ a)/size(exact @ a))) for a in (w['head'], w['draft.hidden']))
                off = float(size(size(logits[i]-np.take_along_axis(want, words[i].astype(int), 1))/size(want)))
                gate = float(size(size(gates[i]-exact @ w['draft.hidden'])/size(exact @ w['draft.hidden'])))
                same = (np.array(got[i]) == ours.choose(m, w, token, exact)).mean()
                print(f'{len(entries)} blocks of {depth+1}: {position} tokens before it, logits off by {off:.3f}, gates by {gate:.3f}, '
                      f'the formats alone by {noise:.3f}, same drafts {same:.2f}', flush=True)
                # The attention has 10 bits of a score, and in a chunk all lines are in BFP8, and the FPU leaves the lower bits of keys and values out. That
                # is nothing in the answers of the real model.
                self.assertLess(max(off, gate), (3 if i in chunks else 2)*noise)
                least = np.sort(want, 1)[:, -d.candidates]
                self.assertTrue((np.take_along_axis(want, words[i].astype(int), 1) >= least[:, None]-5*noise*size(want)[:, None]).all())
                alike.append(same)
        self.assertGreater(np.mean(alike), .5)                  # a draft that is another one changes those behind it


class Memory(Small):
    """What the L1 has where nobody has written makes no difference. In a step that are the rows that are not there, and behind a chunk something else
    is there than behind a step: here random bits, some of them infinite or no numbers."""
    shape, draft, stride = dict(widths=(8, 32), chunks=(256,)), 2, 2

    def held(self, s):
        """What the cards keep of the text of a sequence, bit for bit."""
        e, n = self.engine, len(s.tokens)
        slot, (page, *_) = e.slots[s], e.paged_kv.pages_of(e.slots[s])
        return {(name, card): a[slot if len(a) == e.slot_count else page, :, :n].copy() for name, plane in e.storage.planes.items()
                for card, a in enumerate(self.cards.read(plane.tensor))}

    def alike(self, what, runs):
        """runs: of each (logits or None, drafts or None, held()). All are those of the first one: if not, that goes to self.others, for the other
        host goes on."""
        others = []
        for i, run in enumerate(runs[1:], 1):
            others += [(i, name) for name, got, want in zip(('logits', 'drafts'), run, runs[0]) if want is not None and not np.array_equal(got, want)]
            others += [(i, *key, 'from position', int((a != runs[0][2][key]).any((0, 2)).argmax()))
                       for key, a in run[2].items() if not np.array_equal(a, runs[0][2][key])]
        print(f'{what}, {len(runs)} times:', others or 'the same', flush=True)
        self.others += others

    def test_l1(self):
        e, text, self.others = self.engine, np.random.default_rng(6).integers(0, self.model.vocab, 400), []
        sequences, seed = self.reserve(3), 0
        for fill in 200, 33:                            # a chunk into another slot each time
            runs = []
            for s in sequences:
                if s is not sequences[0]:
                    soil(self.cards, seed := seed+1)
                del s.tokens[:]
                self.read(s, text, fill)
                runs.append((None, None, self.held(s)))
            self.alike(f'a chunk of {fill} rows', runs)
        s = sequences[0]
        for n in 1, 3, 8, 13, 32:
            at, runs = len(s.tokens), []
            for i in range(4):
                del s.tokens[at:]
                if i == 3:                              # what a chunk has left, instead of random bits
                    del sequences[1].tokens[:]
                    self.read(sequences[1], text, 200)
                elif i:
                    soil(self.cards, seed := seed+1)
                logits = self.run_rows([s], [text[at:at+n]], predict=True, full=True)
                if i in (1, 2):
                    soil(self.cards, seed := seed+1)
                runs.append((logits, np.array(e.draft_multi([(e.slots[s], at+n, 7)], 7)), self.held(s)))
            self.assertTrue(np.isfinite(runs[0][0]).all())
            self.alike(f'{n} rows behind {at}', runs)
        self.assertFalse(self.others)


if __name__ == '__main__':
    unittest.main()
