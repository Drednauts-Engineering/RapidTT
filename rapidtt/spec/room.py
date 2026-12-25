"""What DeepSeek V4.1 takes of the GDDR beside its experts, on every layout that it has run on, and how the experts use the rest.

These numbers belong to the graph and not to a machine: when this was measured, a card had the same bytes left on both hosts, with every precision and in every
run. So a machine only has to say how many hosts and cards it has, how much GDDR and RAM, and in which slots the cards are (machine.py). With other plans or
another draft model they change here, once for all machines: every start says how much the cards had left, and what this table expects.
"""
from dataclasses import dataclass

GDDR_GIB = 32                           # of the cards with which this was measured. What others have more or less, the experts have


@dataclass(frozen=True)
class Room:
    """Tables are [rank][card]. _mib: GDDR in MiB."""
    left_mib: tuple                     # beside the dense matrices, the traces and resident.WORKSPACE. run.reserved() is still to come off
    experts_mib: tuple                  # for experts in the server (server.py), after everything else: what tools/levels.py goes by
    plans_mib: tuple                    # kept for execution plans
    prefill_mib: tuple                  # kept for the paged prefill
    idle_mib: tuple                     # found unused in the longest runs, and given to experts if the cards are large (three.IDLE_FROM)
    mirror_jobs: tuple | None           # [rank] jobs in the calibration from which an expert gets a copy on both cards. None: nobody does
    cache_slots: tuple                  # [rank] homes on the hub that change hands between experts in host RAM, if there is room for so many


# The best number of these homes does not depend on how fast host RAM is: with a quarter of the speed it is the same (computed from the calibration).
# A step gets quicker up to 2,000 or more of them on every layout. A chunk of the prefill gets slower, for it needs nearly all experts: where most of them are
# on the cards (2x2), that counts more. One card of a host with 128 GB of RAM has fewer, 1,300: the RAM does not hold more experts beside them.
LAYOUTS = {
    '2x2': Room(left_mib=((31007, 30761), (31020, 30805)), experts_mib=((26999, 27035), (24314, 25002)),
                plans_mib=((24, 248), (56, 76)), prefill_mib=((808, 624), (1064, 656)), idle_mib=((552, 376), (800, 266)),
                mirror_jobs=(700, 1000), cache_slots=(800, 1000)),
    '1x2': Room(left_mib=((29931, 29423),), experts_mib=((21829, 23151),),
                plans_mib=((256, 256),), prefill_mib=((1064, 800),), idle_mib=((0, 0),), mirror_jobs=None, cache_slots=(2200,)),
    '2x1': Room(left_mib=((29674,), (29680,)), experts_mib=((24403,), (19502,)),
                plans_mib=((256,), (256,)), prefill_mib=((808,), (1064,)), idle_mib=((0,), (0,)), mirror_jobs=None, cache_slots=(2000, 2000)),
    '1x1': Room(left_mib=((27235,),), experts_mib=((16248,),),
                plans_mib=((256,),), prefill_mib=((1232,),), idle_mib=((0,),), mirror_jobs=None, cache_slots=(2000,)),
}


def extra_slots(layout, precision):
    """On one pair, compact can use all 64 homes per layer. These are optional, not part of the minimum for starting."""
    return 40*64-LAYOUTS['1x2'].cache_slots[0] if layout == '1x2' and precision == 'compact' else 0


def more(gddr_gib):
    """Bytes that a card with so much GDDR has beside the numbers above."""
    return gddr_gib-GDDR_GIB << 30


# So much less than the cards of tools/sim, on which NN was measured, do real ones have: up to 116 MB (Muse Glimmer on four), and 51 to 87 elsewhere
REAL = 128 << 20

# Per-card bytes before optional copies or movable experts (tests/test_nn_whole.py, tools/sim 0, 0x2, 0x4).
# The last two figures include the encoder, other weights, traces, workspace and allocator gaps, not the slots or pool.
# Both the page and the slot are independent of the weight formats. The second level is high, or compact for Mistral.
NN = {
    'muse-glimmer-1.5': {   # cards: page, slot, saved without images, fixed (standard), fixed (second level)
        1: (28966912, 131465216, 2280663040, 22876217856, None),
        2: (14483456, 65732608, 2238711808, 14476710912, 21988086784),
        4: (14483456, 54591488, 2220328960, 10333273088, 14272904192)},
    'qwen4-35b-a3b': {
        1: (50552832, 123047936, 106954752, 26587582976, None),
        2: (50552832, 62498816, 213909504, 16418025984, 24653541888),
        4: (50552832, 32224256, 53477376, 11008552768, 15084105536)},
    'mistral-5-nano': {
        1: (28606464, 135610368, 2058485760, 8115655680, 7121384448),
        2: (28606464, 68001792, 1954480128, 6342970368, 5895318528),
        4: (28606464, 34197504, 1927741440, 4836063232, 4611601408)},
    'mistral-5-flash': {
        4: (41320448, 71146496, 2091984896, 9820104704, 8925304832)},
}
