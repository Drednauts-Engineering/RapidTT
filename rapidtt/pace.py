"""A rest for the cards between two chunks of a prompt, so that their firmware does not hold them back for longer.

Chunks that follow each other want more than the 300 W that a card may take, on the average of a second. So its firmware lowers the clock of the cores, from
1,350 MHz to 800 at the least. If the card still takes more there, it sets a flag, and the cores do a third of their products until the clock is back at its
most. While chunks follow each other that does not happen: a hot card has read 131,072 tokens in 48.9 s, and in 32 with rests.

As long as the power decides, a chunk takes its energy by 300 W, with a rest or without: the clock is higher then. So the cards rest when their clock is near its
least, or falls so fast that it soon will be: the firmware looks back on a second, and lowers the clock for what the card took before. How near that is differs
from card to card and with the heat, so the clock itself has to say it. A prompt that is over in a moment gets no rest. It would only wait. But behind others
it does: what it leaves to the next one is a card at its least clock.

Only for the cards of one host. A host that rests first waits until its cards are idle, and for a mesh of two hosts TT-Metal has both come for that
(synchronize_device() ends with a barrier). If only one of them wants a rest, it waits for the other one, and that one for its cards: both stand still."""
from pathlib import Path
import time

from .weight_dma import DRIVER, device_file

LEAST, NEAR = 800, 60       # MHz: the firmware of a Blackhole goes no lower, and from so far above it on the cards rest
STEEP = 3                   # at the least clock the rest is STEEP*NEAR/(LEAST+NEAR) of the time that the cards have worked since the last look
HORIZON = .8                # s: where the clock will be by then counts, if it falls on as it has since the last look
LONGEST = .3                # s of a rest: that takes 45 W from the average of a second
EVERY = .15                 # s of work between two looks, or more: the clock goes in steps of 6 MHz
SHORT, FRESH, PAUSE = 1.25, 3, 1            # s: with less work left than SHORT nobody rests in the first FRESH of it. After a PAUSE it begins anew


class Card:
    """Its clock. To read it takes 14 us, and nobody can keep the reader waiting: it is a file of the driver. (To open the card for a look at the flag of the
    firmware took up to 1.2 s in a server, while another thread was pinning memory.)"""
    def __init__(self, tt, chip, root=DRIVER):
        """chip: its number, as TT-Metal counts them."""
        self.device = device_file(tt, chip, root)
        self.clock = Path(root)/self.device[5:].replace('/', '!')/'tt_aiclk'

    def mhz(self):
        return int(self.clock.read_text())


def cards(tt, chips, root=DRIVER):
    """[Card] of these chips. None where the driver is not there: in a simulator."""
    return [Card(tt, chip, root) for chip in chips] if Path(root).exists() else []


class Pace:
    def __init__(self, cards, drain):
        """cards: [Card] of this rank. drain: waits until they have nothing left to do."""
        self.cards, self.drain = cards, drain
        self.busy, self.rows = 0., 0        # since the last look: s of work, and the rows of the chunks that have come to their end
        self.seen = None                    # when the last look was, and the MHz
        self.began, self.until = 0., -PAUSE # of the work without a pause

    def reads(self, seconds, rows=0):
        """The cards were busy for so long, with a prompt and with the steps of others. rows: of the chunk of it that has come to its end, if one has."""
        self.busy, self.rows, now = self.busy+seconds, self.rows+rows, time.monotonic()
        if now-seconds > self.until+PAUSE:
            self.began = now-seconds
        self.until = now

    def rest(self, left):
        """Before the next piece of a prompt. left: the rows of all prompts that chunks have still to read. Returns the s of the rest."""
        if not self.cards or not self.rows or self.busy < EVERY:
            return 0.
        busy, rows, self.busy, self.rows = self.busy, self.rows, 0., 0
        if left*busy < SHORT*rows and self.until < self.began+FRESH:
            return 0.
        # The host is a little ahead of the cards: they are at the end of the last chunk, so this is their clock under load.
        try:
            now, mhz = time.monotonic(), min(card.mhz() for card in self.cards)
        except OSError as exc:              # they can read without this
            print(f'nobody looks at the clock of the cards any more: {exc}', flush=True)
            self.cards = []
            return 0.
        (then, was), self.seen = self.seen or (0., mhz), (now, mhz)
        soon = mhz-HORIZON*max(0, was-mhz)/(now-then)
        if soon >= LEAST+NEAR:
            return 0.
        begin = time.monotonic()
        self.drain()
        idle = time.monotonic()
        time.sleep(min(LONGEST, (busy+idle-begin)*STEEP*(LEAST+NEAR-soon)/(LEAST+NEAR)))
        return time.monotonic()-idle
