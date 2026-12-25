"""run.engine(): what it builds from the options, in which order it closes that, and what is closed after each failure."""
import io
from pathlib import Path
import re
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

from rapidtt import run, vision
from rapidtt.nn.patches import ORDER
from rapidtt.v41 import chunk_expert_products, chunk_weights
from rapidtt.v41.batch_plans import BatchPlanCache

FLAGS = ('--rank', '1', '--graph', '--session')


class Life(unittest.TestCase):
    """The parts are stand-ins that only take notes."""
    def use(self, *flags, fail=None, chunked=False, **options):
        """Build an engine, work with it and close it. fail: the step that raises. Returns the steps."""
        log = []

        def step(name, result=None):
            def call(*args, **kwargs):
                log.append(name)
                if name == fail:
                    raise RuntimeError(f'{name} failed')
                return result
            return call
        link = NS(rank=1, initialize=step('pair'), connect=step('sockets'), stats=dict, close=lambda success: step(f'link {success}')())
        tt = NS(synchronize_device=lambda card: step(f'drain {card}')(), distributed_context_barrier=step('barrier'))
        device = self.device = MagicMock(tt=tt, cards=['0', '1'], load_seconds=0., save_routes=step('routes'),
                                         close=lambda meet: (meet(), step('cards closed')()))
        self.model = MagicMock(micro=8, ngram_ahead=0, input_rows=7, close=step('engine closed'))
        with (patch('rapidtt.v41.fabric.Fabric.stdio', return_value=link), patch('rapidtt.v41.release_weights.Store'),
              patch('rapidtt.v41.card_weights.Resident', side_effect=step('cards', device)) as self.cards,
              patch('rapidtt.v41.expert_store.attach'), patch('rapidtt.v41.draft_graph.reserve_l1'),
              patch('rapidtt.v41.weight_shares.distribute', step('weights')), patch('rapidtt.v41.expert_loading.preload', step('experts')),
              patch('rapidtt.v41.executor.Executor', side_effect=step('engine', self.model)) as self.executor,
              patch('sys.stderr', io.StringIO())):
            args = run.options([*FLAGS, *flags], chunked=chunked)
            try:
                with run.engine(args, **options) as model:
                    self.assertIs(model, self.model)
                    step('work')()
                self.assertIsNone(fail)
            except RuntimeError as exc:
                self.assertEqual(str(exc), f'{fail} failed')
        return log

    BUILT = ['pair', 'cards', 'sockets', 'weights', 'experts', 'engine', 'work']
    CLOSED = ['link True', 'engine closed', 'drain 0', 'drain 1', 'barrier', 'cards closed']

    def test_a_good_end(self):
        self.assertEqual(self.use('--dspark'), [*self.BUILT, *self.CLOSED])
        self.assertEqual(self.model.ngram_ahead, run.NGRAM_AHEAD)
        self.assertEqual(self.use('--save-routes', 'routes.npz'), [*self.BUILT, *self.CLOSED, 'routes'])
        self.assertEqual(self.model.ngram_ahead, 0)

    def test_what_was_open_is_closed_after_a_failure(self):
        for i, name in enumerate(self.BUILT):
            closed = ['link False', *(['engine closed'] if name == 'work' else []), *(['cards closed'] if i > 1 else [])]
            with self.subTest(name):
                self.assertEqual(self.use(fail=name), [*self.BUILT[:i+1], *closed])

    def test_options_of_the_server(self):
        self.use()
        self.assertEqual((self.cards.call_args.kwargs['chunked'], self.executor.call_args.kwargs['plans']), (False, None))
        hub, leaf = self.device.reserve_bytes
        self.use(chunked=True, plans=BatchPlanCache)
        self.assertEqual((self.cards.call_args.kwargs['chunked'], self.executor.call_args.kwargs['plans']), (True, BatchPlanCache))
        prefill = [chunk_expert_products.SECOND+bank for bank in chunk_weights.BANK]            # the results of a second pass, and the weights of a layer ahead
        self.assertEqual([round(n/2**20) for n in prefill], [186, 206])
        self.assertEqual(self.device.reserve_bytes, (hub+prefill[0], leaf+prefill[1]+vision.reservation()))         # it takes images
        self.assertTrue(self.executor.call_args.kwargs['images'])
        self.use('--no-images', chunked=True)
        self.assertEqual((self.device.reserve_bytes, self.executor.call_args.kwargs['images']), ((hub+prefill[0], leaf+prefill[1]), False))
        self.assertEqual(self.model.no_images, 'it was started with --no-images')

    def test_images_on_nn(self):
        """The engine of the other models gets the encoder if its weights are there, and if nobody has said --no-images."""
        model = NS(holes=lambda: [1], storage=NS(page_bytes=lambda: 1), seconds=dict(compile=0., record=0.), programs={}, traces=lambda: 0,
                   paged_kv=NS(total_pages=1), images=None, close=lambda: None)
        for there, flags, encoder, why in ((True, (), vision.Converted, 'None'), (False, (), None, f'its encoder are missing, the folder vision-{ORDER} beside'),
                                           (True, ('--no-images',), None, 'it was started with --no-images')):
            model.no_images = None
            with (self.subTest(there=there, flags=flags), patch('rapidtt.nn.cards.Cards'), patch('rapidtt.nn.weights.Weights'), patch('rapidtt.nn.link.MeshLink'),
                  patch('rapidtt.nn.engine.StepEngine', return_value=model) as engine, patch.multiple(run.nets, graph=MagicMock(), close=MagicMock(), create=True),
                  patch.object(run, 'MACHINE'), patch.object(run, 'PRECISION'), patch.object(run.Link, 'stdio'), patch.object(vision.Converted, 'there', return_value=there),
                  patch.object(vision.Converted, 'bytes', return_value=7), patch('sys.stderr', io.StringIO())):
                run.nets.graph.return_value.trace_bytes = 1
                with run.nn_engine(run.options([*FLAGS, *flags])) as got:
                    self.assertIs(got, model)
                self.assertIs(engine.call_args.kwargs['encoder'], encoder)
                self.assertIn(why, str(model.no_images))
                # Before a card is opened the model says whether it has room, beside the encoder
                self.assertEqual(run.nets.graph.return_value.require.call_args.args[1:], (run.LAYOUT.ranks, run.LAYOUT.cards, 7 if encoder else 0))

    def test_who_builds_an_executor_closes_the_cards(self):
        """Executor.close() leaves them open, and cards that a process leaves open need a reset before the next one."""
        builders = [p for p in Path(run.__file__).parent.glob('*.py')
                    if re.search(r'(?<!class )\bExecutor\(', p.read_text(encoding='utf8'))]
        self.assertIn('run.py', [p.name for p in builders])
        self.assertEqual([p.name for p in builders if 'close_engine(' not in p.read_text(encoding='utf8')], [])


if __name__ == '__main__':
    unittest.main()
