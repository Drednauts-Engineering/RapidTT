"""A set that can be stopped at any time: the same conversion goes on behind the last complete tensor.

Until it is complete it has no index.json, so nothing reads it. index.part.json says which tensors it has. A converter writes one tensor after the other, so
when the next one gets its room, all before it are complete.
"""
import json
from pathlib import Path
import time

from rapidtt.nn.weights import TILE, TILE_BYTES, check_versions

from .release import Set


def save(path, index):
    """Commit progress only after all the files it names are ready."""
    new = path.with_suffix('.new')
    new.write_text(json.dumps(index))
    new.replace(path)


class Resumable(Set):
    def __init__(self, folder, about, definition=1):
        self.journal = Path(folder)/'index.part.json'
        self.part = None                                    # of Set: its own way to go on, which keeps whole files alone
        if not self.journal.exists():
            if Path(folder).exists() and any(Path(folder).iterdir()):
                raise ValueError(f'{folder} is not empty and is no set that was begun: name another folder, or remove it')
            Path(folder).mkdir(parents=True, exist_ok=True)
            Path(folder).rmdir()
            super().__init__(folder, about, None, definition)
            self.keep()
            return
        self.folder, self.index = Path(folder), json.loads(self.journal.read_text())
        check_versions(self.journal, self.index, definition)
        if self.index['about'] != json.loads(json.dumps(about)):
            raise ValueError(f'{folder} was begun with other texts, another release or another level: name another folder, or remove it')
        ends = {}
        for t in self.index['tensors'].values():
            down, across = (-(-n//TILE) for n in t['shape'])
            ends[t['file']] = max(ends.get(t['file'], 0), t['offset']+down*across*TILE_BYTES[t['format']])
        for path in self.folder.glob('*.bin'):              # what was begun and not finished
            if path.stem not in ends:
                path.unlink()
        for file, end in ends.items():
            with open(self.folder/f'{file}.bin', 'r+b') as f:
                f.truncate(end)
        self.files, self.start, self.beside, self.there = set(ends), time.monotonic(), None, {}
        self.say(f'going on: {len(self.index["tensors"])} tensors are there')

    def keep(self):
        save(self.journal, self.index)

    def has(self, name, shape, format):
        t = self.index['tensors'].get(name)
        return bool(t) and (t['shape'], t['format']) == ([*shape], format)

    def room(self, name, shape, format, file='weights'):
        self.keep()
        return super().room(name, shape, format, file)

    def close(self):
        super().close()
        self.journal.unlink()
