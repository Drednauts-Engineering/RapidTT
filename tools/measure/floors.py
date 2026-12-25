"""The least time that a program can take on a card, from what it has to move and to compute.

Every number says where it is from. "earlier" are measurements on these cards for DeepSeek V4.1, before the tools of this folder.
"""
from pathlib import Path

CLOCK = 1350.                       # clocks in a us at most (1.35 GHz). They are fewer while the whole board takes more than 300 W (docs/measure.md):
                                    # the FPU, the SFPU, the cores and the NoC follow this clock, the GDDR and the links do not
CORES = 110                         # that programs can use: 140 on the chip, 120 of them work, 10 are for the dispatcher
GDDR = 499e3                        # bytes in a us of a card: the most that was measured, 97 % of the nominal 512. The head of Glimmer on four cards
                                    # reads 190.5 MB in 382.2 us. Earlier: 490, and 482 in a program of its engine
FPU = 2048                          # products of an MVMUL: 8 x 16 of 16. It takes a clock and a phase (earlier)
PHASES = dict(LoFi=1, HiFi2=2, HiFi3=3, HiFi4=4)
SFPU = 32                           # lanes of an instruction, which takes a clock (earlier)
NOC = 86.4e3                        # bytes in a us through one link: 64 in a clock. Into one core over both NoCs 137e3 were measured (earlier)
LINK = 46.1e3                       # bytes in a us from card to card and direction, with the packets of 4 KiB that everybody uses: measured between two
                                    # cards of a host (measured once), nominal 100e3. With 8 KiB it was 59.6e3 one way, but both ways 8 % more only
PCIE = .92                          # of what the link of a slot can carry: 7.2 of 7.88 GB/s were measured on Gen4 x4 (tests/test_nn_tiers.py)
RAM = 52.5e3                        # bytes in a us that the RAM of a host of ours gives to a card: 91 % of DDR5-3600 on two channels (docs/measure.md)
LAUNCH = 891                        # clocks of a program that does nothing on all cores (tests/test_measure.py: 14,391 for one that waits for 13,500)
TILE = dict(bfp2=320, bfp4=576, mxfp4=576, bfp8=1088, bf16=2048, fp32=4096)            # bytes of 32 x 32 values


def floor(reads=0, writes=0, macs=0, fidelity='HiFi4', sfpu=0, links=0, host=0, slot=RAM, clock=CLOCK):
    """us of each thing that a program has to do, if nothing else were in the way: the largest one is the floor. All for one card. reads, writes: bytes of
    the GDDR. macs: products, with the rows rounded up to 8, for the FPU does no fewer. sfpu: instructions of the SFPU, of all cores together.
    links: bytes to each neighbour. host: bytes from the RAM of the host. slot: how many of them come in a us, see slot(). clock: clocks in a us."""
    us = dict(GDDR=(reads+writes)/GDDR, FPU=macs*PHASES[fidelity]/(FPU*CORES*clock), SFPU=sfpu/(CORES*clock), link=links/LINK, PCIe=host/slot, launch=LAUNCH/clock)
    return {k: v for k, v in us.items() if v}


def slot(address, root='/sys/bus/pci/devices'):
    """Bytes in a us from the RAM of the host to the card at this PCI address: what the RAM gives, or what goes through the slot, by the generation and
    the lanes that it has now."""
    speed, lanes = (Path(root, address, f'current_link_{what}').read_text() for what in ('speed', 'width'))
    return min(RAM, PCIE*float(speed.split()[0])*1e3/8*128/130*int(lanes))


def product(rows, inputs, outputs, format, fidelity='HiFi4', cards=1):
    """What rows [rows, inputs] times a matrix [inputs, outputs] in the GDDR needs of each of the cards that share the matrix: for measure.program()."""
    tiles = -(-inputs//32)*-(-outputs//32)/cards
    return dict(reads=tiles*TILE[format], macs=-(-rows//8)*8*tiles*1024, fidelity=fidelity)
