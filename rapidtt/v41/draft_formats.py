"""The formats of the draft model's weights on the cards, from the precision profile: bits of a BFP page.

They change what is proposed and nothing else. The target, its head and every token that is committed keep theirs, so a
different proposal only changes how many rows of a block are right.
"""
from ..spec import PRECISION

FORMATS = {part: PRECISION.bits('draft.'+part) for part in ('attention', 'shared', 'head', 'main', 'seed', 'experts')}
