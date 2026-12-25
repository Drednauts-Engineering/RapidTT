"""Who has a card open. A second program on a card, or a reset under a program, ends in a hang or a crash, so whatever opens or resets a card looks first.

Nothing but the standard library: this source can be sent to another host and run there with the Python of the runtime."""
import os


def holders(cards, devices='/dev/tenstorrent', proc='/proc'):
    """[(card, pid, command)] of the processes that have one of these cards (their numbers) open, this one left out. Those of other users cannot be seen.

        for card, pid, command in holders([0]):
            raise SystemExit(f'card {card} is in use by process {pid} ({command})')"""
    wanted = {}
    for card in cards:
        wanted[f'{devices}/{card}'] = wanted[os.path.realpath(f'{devices}/{card}')] = int(card)
    found = []
    for pid in sorted((int(name) for name in os.listdir(proc) if name.isdigit()), reverse=False):
        if pid == os.getpid():
            continue
        try:
            fds = os.listdir(f'{proc}/{pid}/fd')
        except OSError:             # it has ended, or it is somebody else's
            continue
        held = set()
        for fd in fds:
            try:
                target = os.readlink(f'{proc}/{pid}/fd/{fd}')
            except OSError:
                continue
            if target in wanted:
                held.add(wanted[target])
        if not held:
            continue
        try:
            with open(f'{proc}/{pid}/cmdline', 'rb') as f:
                command = f.read().replace(b'\0', b' ').decode(errors='replace').strip()[:100]
        except OSError:             # it has ended
            continue
        found += [(card, pid, command) for card in sorted(held)]
    return found
