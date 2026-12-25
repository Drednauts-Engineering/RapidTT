"""What the scheduler needs from an engine: one rank of a model on its cards.

BatchDriver, the single-request Driver, lookup.graph_greedy and the warm-up of BatchPlanCache use an engine through
this class only. execution.Executor implements it for DeepSeek V4.1; the engine of another model does the same.

Both ranks make the same calls with the same arguments in the same order, because a call may exchange frames between
them. Where a rank may see something else, the member says so. A member with a default is an ability that an engine may
lack. The scheduler reads the numbers for every step, so they are plain attributes.

What takes long, an image or a chunk of a prompt, is a generator, so that steps of other sequences fit in between. Before each
piece of the work it yields about how many ms that piece takes. It takes them from a table and not from a clock: by their
sum both ranks decide where the others get a step.
"""
from abc import ABC, abstractmethod


class Sequence:
    """The tokens of a text whose KV an engine has. A step appends to them."""
    def __init__(self):
        self.tokens = []
        self.failed = False         # a step broke off, so the KV is unknown


def complete(work):
    """Such work without a pause, and what it returns."""
    while True:
        try:
            next(work)
        except StopIteration as end:
            return end.value


class Engine(ABC):
    # ---- what was built ------------------------------------------------------------------------------------------
    link: object                    # the other rank: rank, send(), recv(), sent, received
    slot_count: int                 # sequences that keep their KV at the same time
    slot_positions: int             # positions of one sequence
    micro: int                      # rows of a step
    max_rows: int                   # rows of a step that predicts nothing, or that has a group of rows per sequence
    short_limit: int                # steps below this position have programs of their own; slot_positions: they do not
    ngram_ahead = 0                 # prompt rows for one prefill(): as many as prefetch() reads ahead. 0: any number
    paged_kv = None                 # PagedKVAllocator: the page table and who owns each page. None: slots of fixed size
    storage = None                  # KV planes of this rank, for copies: storage.pages[card][name]. None: no cards
    draft = None                    # draft model of this rank; its KV planes are draft.storage. Only passed on to copies
    image_tokens = 0                # positions that an image can have. 0: this engine takes no images
    no_images = 'they are read in chunks, and it runs without'     # why, for whoever sends one

    # ---- what its draft model can do -----------------------------------------------------------------------------
    draft_block = 0                 # tokens it proposes at a time. 0: there is no draft model
    tree = False                    # draft_tree() may answer with a tree

    # ---- what changes --------------------------------------------------------------------------------------------
    slots: dict                     # {sequence: its slot}
    last_ids: list                  # the most likely next token of every row of the last step that predicted
    draft_cold = False              # the first proposal is still to come: it compiles and records the draft
    holds_ids = False               # set by the scheduler: a step may leave its message with the IDs for behind the launch of the next draft
    certain = None                  # set by the scheduler for one run(): says of its IDs whether nothing is to be decided before the next step. Then an engine may begin that one, or its draft, at once
    launch_next = None              # set by the scheduler for the same run(): launches the next draft, for which all cards wait. To be called as soon as certain() has said yes
    again = False                   # it said so of the last step, on both ranks
    failed = False                  # a step broke off, so the KV is unknown: only close() is left
    input_rows = 0                  # rows fed since warmed()
    recorded = 0                    # steps recorded since warmed()
    warm = False                    # warmed() was called

    # ---- slots ---------------------------------------------------------------------------------------------------
    @abstractmethod
    def reserve(self, sequences, *, preferred=None):
        """Give every sequence a slot, if it has none. preferred: {sequence: the slot it should get}."""

    @abstractmethod
    def retire(self, sequences):
        """Take their slots back and drop what was drafted ahead. The KV stays until another sequence uses the slot."""

    def sync_page_table(self):
        """Send the page table to the cards, if it changed. Its next reader is the next step."""

    def kv_changed(self):
        """KV of a slot is now something that no step wrote: a restored copy, or rows of an earlier sequence."""

    # ---- steps ---------------------------------------------------------------------------------------------------
    @abstractmethod
    def run(self, sequences, chunks, predict, full=False, *, group=0, tree=None, short=None):
        """One step: append chunks[i] to sequences[i]. Returns last_ids, or with `full` the logits [row, token].

        predict: the rows predict their next tokens. Without it the step only writes KV.
        full: the logits come back to the rank with the head, None to the others. See defer_logits.
        group: every sequence has this many rows, a drafted block. Such a step can have max_rows rows.
        tree: draft_tree.Comb, the tree whose rows these are. The accepted leaf needs relocate().
        short: run the programs for short (True) or long (False) sequences, for a warm-up. None: as the positions say.
        A sequence takes back rows by cutting its tokens; the next step writes over them."""

    @abstractmethod
    def prefill(self, sequences, chunks):
        """Append chunks[i] to sequences[i] without predictions, in as many steps as it takes."""

    def prefetch(self, prompts, start, stop):
        """The positions start..stop of the prompts come next: read what they need while the steps before them run."""

    def defer_logits(self):
        """From now on a full step may answer with a ticket, and its logits are read while the next step runs.

        Returns what redeems tickets: is_ticket(result), take(ticket). None: this rank gets no logits, or at once."""
        return None

    def flush_logits(self):
        """Start the transfer of the last full step's logits, if it still waits for a next step."""

    def undefer_logits(self):
        """Full steps answer with logits again. Tickets that were not taken are lost."""

    # ---- images: only the chunked prefill feeds their rows ---------------------------------------------------------
    def add_image(self, base, grid, pixels):
        """Keep an image for the prompts that have its IDs, from base on (images.py). Nothing is computed yet.
        pixels: uint8 [height, width, 3] of grid.size."""
        raise NotImplementedError('this engine takes no images')

    def drop_image(self, base):
        """Forget an image. The KV of its rows stays valid, but no sequence can be fed more of them."""
        raise NotImplementedError('this engine takes no images')

    def encode_image(self, ids):
        """Compute the images that have these IDs, a generator (see above). At its end their rows can be fed."""
        raise NotImplementedError('this engine takes no images')

    # ---- drafts --------------------------------------------------------------------------------------------------
    def draft_proposal(self, pos, token, limit, slot=0):
        """Up to `limit` tokens that may follow `token`, the next input of the sequence in `slot`, at position pos."""
        raise NotImplementedError('this engine has no draft model')

    def draft_tree(self, pos, token, limit, slot=0):
        """draft_proposal() and the draft_tree.Comb made of its alternatives, None if a chain is better."""
        return self.draft_proposal(pos, token, limit, slot=slot), None

    def draft_multi(self, entries, depth):
        """`depth` proposals for each of entries [(slot, pos, token)], or fewer if the next step has no rows for all of them. None: not for so many sequences."""
        return None

    def draft_ahead(self, pos, history, slot=None):
        """Start what draft_proposal(pos, history[-1]) will ask for. history: the last tokens, as many as an n-gram."""

    def draft_multi_ahead(self, entries, depth):
        """Start what draft_multi() with the same arguments will ask for."""

    def drafting_ahead(self):
        """Whether something that was started ahead has not been asked for. Only the rank that drafts knows."""
        return False

    def discard_drafts(self):
        """Forget what was started ahead: another sequence or kind of step comes next."""

    def relocate(self, source, target, slot=0):
        """The accepted leaf of a tree was fed at position `source`, its place is `target`: move its KV there."""
        raise NotImplementedError('this engine drafts no trees')

    # ---- recordings: a shape of step is compiled and recorded once, then replayed --------------------------------
    @abstractmethod
    def step_key(self, rows, predict, sequences=1, group=0, short=False):
        """Names the recording that a step of this shape replays. For the same key it is the same one."""

    def is_recorded(self, rows, group, short=False):
        """Whether a predicting step with this shape is recorded, so that it starts at once. group: rows of each sequence, or 0. short: at positions below short_limit."""
        return True

    def warm_relocation(self):
        """Compile and record what relocate() needs."""

    def warmed(self):
        """The warm-up is over: input_rows and recorded count from zero."""
        self.input_rows = self.recorded = 0
        self.warm = True

    # ---- the end, and logs ---------------------------------------------------------------------------------------
    def drain(self):
        """Wait until no card of this rank has work left. Returns the number of cards."""
        return 0

    def gauges(self):
        """[pace.Card] of this rank, to see how hard they work. None of a simulator."""
        return []

    @abstractmethod
    def close(self):
        """Release everything on the cards but the cards themselves: run.engine() closes those."""

    def last_step(self):
        """The key of the last step, for a log."""
        return None

    def pools(self):
        """Free memory of the cards, for a log."""
        return None

    def draft_times(self):
        """(ns between the start and the request, ns until the answer) of the last proposal, for a log."""
        return None
