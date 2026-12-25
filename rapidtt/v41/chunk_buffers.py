"""How much L1 the circular buffers of a prefill program may take on each card."""
CB_LIMITS = (1_133_248, 1_199_680)


def guard(card, total):
    if card not in (0,1) or not 0 < total <= CB_LIMITS[card]:
        raise ValueError(f'no room for {total} B of circular buffers on card {card}')
