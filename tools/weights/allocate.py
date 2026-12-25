"""Which experts get BFP4: the table with the least expected error for the room that it takes on the cards.

  python3 -m tools.weights.allocate                      what tables of several sizes would give
  python3 -m tools.weights.allocate high --card-gb 66    write high.npz beside the profiles: the best one with up to 66 GB on cards

An expert with a BFP4 matrix is on a card for good (expert_packets.card_only). The size of a table is what these need on the cards of all
hosts together. The others fill what is left there, and host RAM. One price for a byte on a card decides for all: every expert gets
the formats with the least sum of its error, weighed by its use, and the price of its bytes. In BFP2 these are those of a compact
home, for an expert that may be worth BFP4 is worth a home as well.

inputs/MODEL.npz has what was measured of every expert, [layer, expert] (docs/build.md):
  seen        how often rows of the recorded workload chose it, of those that the converted set was not fitted to
  error       of its result on these rows in each of FORMATS: the mean of |y'-y|^2/|y|^2. NaN: never chosen, or not converted
  thinking    how often rows chose it that thinking wrote, which uses other experts than the recorded workload
"""
import argparse
from pathlib import Path

import numpy as np

from rapidtt.spec import ACTIVE, PRECISIONS
from rapidtt.v41.expert_packets import COMPACT, PACKED, card_only, matrix_bytes

INPUTS = Path(__file__).resolve().parent/'inputs'
FORMATS = (2, 2), (2, 4), (4, 2), (4, 4)        # bits of Gate and Up, of Down
STAYS = np.array([card_only(*bits) for bits in FORMATS])
BYTES = np.where(STAYS, [2*matrix_bytes(gate_up)+matrix_bytes(down) for gate_up, down in FORMATS], COMPACT)      # on a card
THINKING = .5       # its share in the use of an expert. The rest is the recorded workload
ROWS = 20           # rows with the mean error of the layer, added to those of an expert because some have few
# KL of the answers against this engine with the released experts: KL[0] + KL[1]*w**POWER + KL[2]*t**POWER, w and t being the mean
# errors of the recorded workload and of thinking. Fitted to five tables that ran on the cards, over 5,376 rows of
# three texts: 0, 23 (two of them), 66 and 89 GB. They are met within .009. One that is left out of the fit is missed by up to
# .02. With this power the first number is what the other matrices cost, .016 when it was measured.
KL, POWER = (.0145, .2857, .8058), .46


def choice(gate_up, down):
    """The index in FORMATS for tables of bits."""
    return (gate_up == 4)*2+(down == 4)


def tables(chosen):
    """The bits of Gate and Up, and of Down."""
    return tuple(np.array(bits, np.int8)[chosen] for bits in zip(*FORMATS))


def _of(values, chosen):
    return np.take_along_axis(values, chosen[..., None], -1)[..., 0]


class Allocation:
    def __init__(self, path=INPUTS/f'{ACTIVE["model"]}.npz'):
        with np.load(path) as z:
            self.seen, measured, self.thinking = (z[k] for k in ('seen', 'error', 'thinking'))
        self.known = ~np.isnan(measured)
        self.measured, rows = np.where(self.known, measured, 0), self.seen[..., None]*self.known
        layer = (rows*self.measured).sum(1, keepdims=True)/np.maximum(rows.sum(1, keepdims=True), 1)
        self.error = np.where(self.known, (rows*self.measured+ROWS*layer)/(rows+ROWS), 0)
        self.use = (1-THINKING)*self.seen/self.seen.sum()+THINKING*self.thinking/self.thinking.sum()

    def at(self, price):
        """For every expert the index in FORMATS. An expert without a measurement stays in BFP2."""
        return np.where(self.known, self.use[..., None]*self.error+price*BYTES, np.inf).argmin(-1)

    def within(self, room):
        """The same for the largest table that needs no more bytes on the cards."""
        low, high = 1e-18, 1e-6         # prices: of the largest table and of the smallest, which has no BFP4
        for _ in range(60):
            price = (low*high)**.5
            low, high = (price, high) if self.on_cards(self.at(price)) > room else (low, price)
        return self.at(high)

    def on_cards(self, chosen):
        """Bytes of the experts that are on the cards for good."""
        return int((STAYS*BYTES)[chosen].sum())

    def elsewhere(self, chosen):
        """Bytes of the others, as they are in host RAM."""
        return np.count_nonzero(~STAYS[chosen])*PACKED

    def kl(self, chosen):
        """The expected KL."""
        workload = (_of(self.measured, chosen)*self.seen).sum()/self.seen.sum()
        thinking = (_of(self.error, chosen)*self.thinking).sum()/self.thinking.sum()
        return KL[0]+KL[1]*workload**POWER+KL[2]*thinking**POWER

    def report(self, chosen):
        gate_up, down = (np.count_nonzero(t == 4) for t in tables(chosen))
        return f'{self.on_cards(chosen)/1e9:10.1f}{self.elsewhere(chosen)/1e9:10.1f}{gate_up:14,}{down:11,}{self.kl(chosen):8.3f}'


HEADER = '  on cards    others  BFP4 Gate/Up  BFP4 Down      KL\n      (GB)      (GB)     (experts)  (experts)'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', nargs='?', help='of the precision profile that is to have the table')
    p.add_argument('--card-gb', type=float, help='what it may need on the cards of all hosts together')
    args = p.parse_args()
    if (args.name is None) != (args.card_gb is None):
        p.error('a name and --card-gb go together')
    a = Allocation()
    print(HEADER)
    if args.name is None:
        smallest, largest = a.on_cards(a.at(1)), a.on_cards(a.at(0))
        for room in (smallest, *range(int(smallest//10**10+1)*10**10, largest, 10**10), largest):
            print(a.report(a.within(room)))
        return
    chosen, path = a.within(args.card_gb*1e9), PRECISIONS/f'{args.name}.npz'
    gate_up, down = tables(chosen)
    np.savez_compressed(path, gu=gate_up, dn=down)
    print(a.report(chosen), '', path, sep='\n')


if __name__ == '__main__':
    main()
