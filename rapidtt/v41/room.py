"""The free room of a card, and whether buffers fit in it.

TT-Metal puts a buffer into the first hole from below that is large enough (FreeListOpt, policy FIRST; tests/test_v41_room.py asks a
real one). So the largest hole says little about many buffers: once some recorded steps have been dropped, the room lies in many
places. Every size here is that in one bank. A buffer of the DRAM or of the traces takes the same of each."""


def read(view):
    """({address: size} of the buffers, [[begin, end]] of the holes from below) of a ttnn.get_memory_view()."""
    used, holes = {}, []
    for block in view.block_table:
        at, size = int(block['address']), int(block['size'])
        if block['allocated'] == 'yes':
            used[at] = size
        elif size:
            holes.append([at, at+size])
    return used, sorted(holes)


def without(holes, buffers):
    """The holes when these buffers {address: size} are gone, too."""
    out = []
    for begin, end in sorted([*map(tuple, holes), *((at, at+size) for at, size in buffers.items())]):
        if out and out[-1][1] == begin:
            out[-1][1] = end
        else:
            out.append([begin, end])
    return out


def fits(holes, sizes):
    """Whether buffers of these sizes find a place, one after the other."""
    left = [end-begin for begin, end in holes]
    for size in sizes:
        for i, room in enumerate(left):
            if room >= size:
                left[i] = room-size
                break
        else:
            return False
    return True
