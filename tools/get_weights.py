"""Downloads the converted weights of a model from a repository: only the files that a level needs on this host, with the
tokenizer of the release. Nothing has to be converted, and the official release is not needed.

  tools/py tools/get_weights.py MODEL[:LEVEL] --cards N              one host with N cards
  tools/py tools/get_weights.py MODEL[:LEVEL] --cards N --host 0|1   one of two hosts, N cards in both together
  tools/py tools/get_weights.py MODEL[:LEVEL] --front                only the files of the release, for a server on a machine without cards
It can be stopped and started again: it goes on where it was. What it has, it does not download again, also not for another
level, and every file is checked against its SHA-256. LEVEL is `standard` if nothing else is said. No package is needed
beside Python. A level that reads only a part of a file gets that part, at its place in the file, and the rest of the file
takes no room (a hole). A level that needs more of it later gets only the rest, into the same file.

--repo      of huggingface.co: ORG/NAME. Default: Drednauts/rapidtt-MODEL, where the weights of this project are
--dir       where the weights go: "weights" of the machine profile. Default: ~/.local/share/rapidtt
--revision  of the repository. Default: main
--jobs      downloads at a time. Default: 4
--spare     two hosts of DeepSeek V4.1: also the other one's packed experts. That host is then faster with some of its own
            experts (54 GB more)
--extra     also what is not needed to run, if the repository has it: calibration, for one who makes weights himself.
            It goes into calibration/ below --dir
--list      say what would be downloaded, and how much it is
--check     read all files again and compare their SHA-256
--replace   overwrite files that are there with another content and were not downloaded by this program
A private repository needs a token in HF_TOKEN, or `hf auth login` once. HF_ENDPOINT names another server than huggingface.co.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import ssl
import sys
import threading
import time
from urllib import error, parse, request

ORG = 'Drednauts'                   # on huggingface.co: the converted weights of a model are in ORG/rapidtt-MODEL
FORMAT = 1                          # of files.json
RECORD = '.rapidtt-weights.json'    # in --dir: the size, time and SHA-256 of what has been checked
CHUNK = 1 << 22
SAVE = 1 << 26                      # how often, in bytes, a download notes how far it is
MARGIN = 1e9                        # bytes that stay free on the disk
TRIES = 8


def need(ok, text):
    if not ok:
        raise SystemExit(f'get_weights: {text}')


def gb(size):
    return f'{size/1e9:.1f}'


# The server --------------------------------------------------------------------------------------------------------------
class _Redirects(request.HTTPRedirectHandler):
    """The token is for the server that was asked, not for the one that it sends us on to."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and parse.urlsplit(newurl).netloc != parse.urlsplit(req.full_url).netloc:
            new.remove_header('Authorization')
        return new


class Server:
    def __init__(self, endpoint, repo, revision, token=None):
        self.base = f'{endpoint.rstrip("/")}/{repo}/resolve/{parse.quote(revision, safe="")}/'
        self.token, self.opener = token, request.build_opener(_Redirects())

    def open(self, path, start=0):
        headers = {'User-Agent': 'rapidtt-get-weights'}
        if start:
            headers['Range'] = f'bytes={start}-'
        if self.token:
            headers['Authorization'] = f'Bearer {self.token}'
        return self.opener.open(request.Request(self.base+parse.quote(path), headers=headers), timeout=60)


def token():
    if found := os.environ.get('HF_TOKEN'):
        return found
    path = Path(os.environ.get('HF_HOME', Path.home()/'.cache/huggingface'))/'token'
    return path.read_text().strip() if path.is_file() else None


def retried(action, what):
    """action() again after a failure of the network or of the server, later every time."""
    for attempt in range(TRIES):
        try:
            return action()
        except (error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, ssl.SSLError) as exc:
            code = getattr(exc, 'code', None)
            if code in (401, 403, 404):
                need(False, f'{what}: the server says {code}. Is the name of the repository right, and is there a token if it is private?')
            if attempt == TRIES-1:
                need(False, f'{what}: {exc}. What has arrived is kept: start the same command again')
            time.sleep(min(60, 2**attempt))


def manifest(server, model):
    def read():
        with server.open(f'{model}/files.json') as r:
            return json.loads(r.read())
    out = retried(read, f'{model}/files.json')
    need(out.get('format') == FORMAT and out.get('model') == model,
         f'{model}/files.json has format {out.get("format")} of {out.get("model")}: this program reads format {FORMAT} of {model}')
    return out


# What is wanted ----------------------------------------------------------------------------------------------------------
def safe(name):
    path = Path(name)
    need(name and not path.is_absolute() and '..' not in path.parts, f'the list of the repository names the file {name!r}')
    return name


def joined(parts):
    """What stands for the content of a file of parts that the list has no SHA-256 of."""
    of = (f'{p["offset"]}:{p["sha256"]}' if 'offset' in p else p['sha256'] for p in parts)
    return hashlib.sha256(','.join(['parts', *of]).encode()).hexdigest()


def taken(entry):
    """Bytes of a file that are downloaded: all of them, or those of the parts that a level reads."""
    return sum(p['size'] for p in entry['parts']) if 'parts' in entry else entry['size'] or 0


def select(found, level, cards, host, front, spare=False, have=(), extras=()):
    """{where it goes: entry of the list} of a level on a host. have: levels that are there already. The pages of experts
    (DeepSeek V4.1) are one file for all levels, with the parts that they need and no others, so these files are made again
    with what `have` needs, too."""
    levels = found['levels']
    need(level in levels, f'{found["model"]} is there in the levels {", ".join(sorted(levels))}, not {level}')
    if not front:
        hosts = 1 if host is None else 2
        need(cards % hosts == 0, f'two hosts have an even number of cards together, not {cards}')
        layout, fits = f'{hosts}x{cards//hosts}', levels[level].get('fits')
        need(fits is None or layout in fits,
             f'{found["model"]} in the level {level} does not fit on {layout} (hosts x cards of each), only on {", ".join(fits or [])}')
    key = '1' if host is None else f'2/{host}'
    out, pages, levels_there = {}, {}, {level, *have}
    there = sorted({e['extra'] for e in found['files'] if 'extra' in e})
    need(set(extras) <= set(there), f'--extra can be {", ".join(there) or "nothing here"}, not {", ".join(sorted(set(extras)-set(there)))}')
    for entry in found['files']:
        if entry.get('extra') not in (None, *extras):
            continue
        at = safe(entry.get('at', entry['path']))
        wanted = key in entry['on'] or spare and key in entry.get('spare', ())
        if not levels_there & set(entry['levels']) or (not at.startswith('releases/') if front else not wanted):
            continue
        if 'pages' in entry:
            pages.setdefault(at, []).append(entry)
        elif level in entry['levels'] or 'index' in entry:
            need(at not in out or out[at]['sha256'] == entry['sha256'], f'the list has two files for {at}')
            out[at] = dict(entry, at=at) if 'index' in entry else entry
    for at, of in pages.items():
        of.sort(key=lambda e: e['path'])
        parts = [dict(path=e['path'], size=e['size'], sha256=e['sha256']) for e in of]
        out[at] = dict(path=at, size=sum(p['size'] for p in parts), sha256=joined(parts), parts=parts, pages=[e['pages'] for e in of])
    need(out, f'the list has no files of level {level} for {"a front end" if front else "these hosts"}')
    return out


def pieces(entry):
    """[(path in the repository, offset in the file, size, SHA-256)]. A part says its offset if the file has holes; else one
    follows the other and they are all of the file."""
    out, end, holes = [], 0, False
    for part in entry.get('parts') or [entry]:
        at = part.get('offset', end) if 'parts' in entry else 0
        holes |= 'parts' in entry and 'offset' in part
        need(at >= end, f'the parts of {entry["path"]} are not in order')
        out.append((safe(part['path']), at, part['size'], part['sha256']))
        end = at+part['size']
    need(end <= entry['size'] if holes else end == entry['size'], f'the parts of {entry["path"]} end at {end} bytes, not {entry["size"]}')
    return out


def grows(have, entry):
    """Whether a file that holds the parts `have` {(offset, bytes, SHA-256)} can become that of an entry, by writing what it
    lacks: they have a part in common, and no other two are in the same place."""
    new = {(at, size, sha) for _, at, size, sha in pieces(entry)}
    return bool(have & new) and all(a == b or a[0]+a[1] <= b[0] or b[0]+b[1] <= a[0] for a in have for b in new)


def digest(path, start=0, size=None, into=None):
    into = hashlib.sha256() if into is None else into
    with open(path, 'rb') as f:
        f.seek(start)
        left = os.fstat(f.fileno()).st_size-start if size is None else size
        while left:
            block = f.read(min(CHUNK, left))
            if not block:
                break
            into.update(block)
            left -= len(block)
    return into


def verified(path, entry):
    """Whether a file has the content that the list says."""
    if path.stat().st_size != entry['size']:
        return False
    if 'parts' in entry:
        return all(digest(path, at, size).hexdigest() == sha for _, at, size, sha in pieces(entry))
    return digest(path).hexdigest() == entry['sha256']


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_bytes(data)
    os.replace(temporary, path)


def write_json(path, value):
    write(path, json.dumps(value).encode())


def layer_index(entry, wanted):
    """The index of the pages of a layer of experts, from the parts that its files have here."""
    base, experts, sizes = entry['at'].removesuffix('.json'), {}, {}
    for at, other in sorted(wanted.items()):
        if at.startswith(base+'.') and 'pages' in other:
            key, offset = other['pages'][0]['key'], 0
            for part in other['pages']:
                for expert, calib_rank, size in part['experts']:
                    experts.setdefault(str(expert), dict(calib_rank=calib_rank))[key] = [offset, size]
                    offset += size
            sizes[key] = offset
    return json.dumps(entry['index'] | dict(bytes=sizes, experts=experts)).encode()


def write_index(folder, entry, wanted):
    """Writes layer-NN.json and layer-NN.sha256, and gives their SHA-256. The files of pages are there."""
    name = entry['at']
    base = name.removesuffix('.json')
    data = layer_index(entry, wanted)
    lines = [f'{digest(folder/at).hexdigest()}  {Path(at).name}\n' for at in sorted(wanted) if at.startswith(base+'.') and 'pages' in wanted[at]]
    listing = ''.join([*lines, f'{hashlib.sha256(data).hexdigest()}  {Path(name).name}\n']).encode()
    out = {name: data, base+'.sha256': listing}
    for at, content in out.items():
        write(folder/at, content)
    return {at: hashlib.sha256(content).hexdigest() for at, content in out.items()}


class Record:
    """What has been checked: {name: [size, mtime_ns, SHA-256, [[SHA-256, size, offset] of its parts] or None]}, and the levels
    of every model that are there."""
    def __init__(self, folder):
        self.folder, self.path = folder, folder/RECORD
        found = json.loads(self.path.read_text()) if self.path.is_file() else {}
        self.files, self.levels = found.get('files', {}), found.get('levels', {})
        self.lock = threading.Lock()

    def known(self, name):
        """The SHA-256 of a file that has not changed since it was checked, None if it has or was not."""
        try:
            stat = (self.folder/name).stat()
        except OSError:
            return None
        size, mtime, sha, _ = self.files.get(name, (None, None, None, None))
        return sha if (size, mtime) == (stat.st_size, stat.st_mtime_ns) else None

    def note(self, name, sha, parts=None):
        stat = (self.folder/name).stat()
        with self.lock:
            self.files[name] = [stat.st_size, stat.st_mtime_ns, sha, parts and [[p['sha256'], p['size'], p.get('offset')] for p in parts]]
            self.save()

    def touch(self, name):
        """A file that was known got more parts beside those that it had: what is known of it still holds."""
        stat = (self.folder/name).stat()
        with self.lock:
            self.files[name] = [stat.st_size, stat.st_mtime_ns, *self.files[name][2:]]
            self.save()

    def held(self, name):
        """[(offset, bytes, SHA-256)] of what a file holds, as far as it was checked."""
        size, _, sha, parts = self.files[name]
        if not parts:
            return [(0, size, sha)]
        out, end = [], 0
        for part, n, *at in parts:
            at = end if not at or at[0] is None else at[0]
            out.append((at, n, part))
            end = at+n
        return out

    def same(self, name):
        """The names of the record that are the same file as `name` on this disk."""
        def of(n):
            try:
                stat = (self.folder/n).stat()
            except OSError:
                return None
            return stat.st_dev, stat.st_ino
        found = of(name)
        return [n for n in list(self.files) if found and of(n) == found]

    def save(self):
        write_json(self.path, dict(files=self.files, levels=self.levels))

    def parts(self):
        """{SHA-256 of a part: (file, offset, bytes)} of the files of parts that are there."""
        out = {}
        for name, (_, _, sha, parts) in self.files.items():
            if parts and self.known(name) == sha:
                for at, size, part in self.held(name):
                    out[part] = self.folder/name, at, size
        return out


class Progress:
    def __init__(self, total, done):
        self.total, self.done, self.first, self.start, self.said = total, done, done, time.monotonic(), 0
        self.lock, self.stop = threading.Lock(), threading.Event()

    def add(self, size):
        with self.lock:
            self.done += size
            now = time.monotonic()
            if now-self.said >= 5:
                self.said = now
                rate = (self.done-self.first)/max(now-self.start, 1e-9)
                print(f'get_weights: {gb(self.done)} of {gb(self.total)} GB, {rate/1e6:.0f} MB/s', file=sys.stderr, flush=True)


class Download:
    """One file, in <name>.part until all of it is there and checked. <name>.part.json says how far each of its pieces is."""
    def __init__(self, folder, name, entry):
        self.name, self.entry, self.pieces = name, entry, pieces(entry)
        self.to, self.part, self.state = folder/name, folder/f'{name}.part', folder/f'{name}.part.json'
        self.lock, self.done = threading.Lock(), [0]*len(self.pieces)
        try:
            state = json.loads(self.state.read_text())
            if state['sha256'] == entry['sha256'] and self.part.is_file() and len(state['done']) == len(self.pieces):
                self.done = [min(n, size) for n, (_, _, size, _) in zip(state['done'], self.pieces)]
        except (OSError, ValueError, KeyError):
            pass

    def prepare(self, there):
        """there: {SHA-256 of a part: (file, offset, bytes)}. Those parts are copied from here, not downloaded."""
        self.to.parent.mkdir(parents=True, exist_ok=True)
        if not self.part.is_file() or not any(self.done):
            self.part.unlink(missing_ok=True)
        with self.part.open('ab') as f:
            f.truncate(self.entry['size'])                  # a hole: it takes no room before it is written
        for i, (_, at, size, sha) in enumerate(self.pieces):
            if self.done[i] < size and sha in there:
                source, offset, n = there[sha]
                with open(source, 'rb') as f, open(self.part, 'r+b') as g:
                    f.seek(offset)
                    g.seek(at)
                    left = n
                    while left and (block := f.read(min(CHUNK, left))):
                        g.write(block)
                        left -= len(block)
                self.save(i, size)                          # checked like a downloaded one

    def start_from(self, source, have):
        """The file is made out of `source`, which holds the parts `have` of it already: the same file under a second name, so
        nothing is on the disk twice, and only what it lacks is written into it."""
        self.to.parent.mkdir(parents=True, exist_ok=True)
        if not (self.part.is_file() and os.path.samefile(source, self.part)):
            link(source, self.part)
            self.done = [0]*len(self.pieces)
        for i, (_, at, size, sha) in enumerate(self.pieces):
            if (at, size, sha) in have:
                self.done[i] = size                         # checked like a downloaded one

    def save(self, i, done):
        with self.lock:
            self.done[i] = done
            write_json(self.state, dict(sha256=self.entry['sha256'], done=self.done))

    def piece(self, server, i, progress):
        path, at, size, sha = self.pieces[i]
        for again in range(2):
            done = retried(lambda: self._fetch(server, i, progress), path)
            if digest(self.part, at, size).hexdigest() == sha:
                self.save(i, done)
                return
            progress.add(-size)
            self.save(i, 0)
        need(False, f'{path} arrives with another SHA-256 than the list says. Is the repository changing? Start again')

    def _fetch(self, server, i, progress):
        path, at, size, _ = self.pieces[i]
        start = self.done[i]
        if start >= size:
            return size
        with server.open(path, start) as r:
            if start and r.status != 206:                   # the server sends all of it: begin again
                progress.add(-start)
                start = 0
            fd = os.open(self.part, os.O_WRONLY)
            try:
                saved = start
                while start < size:
                    if progress.stop.is_set():
                        raise KeyboardInterrupt
                    block = r.read(min(CHUNK, size-start))
                    if not block:
                        raise ConnectionError(f'{path} ended at {start} of {size} bytes')
                    view = memoryview(block)
                    while view:
                        n = os.pwrite(fd, view, at+start)
                        start, view = start+n, view[n:]
                    self.done[i] = start
                    progress.add(len(block))
                    if start-saved >= SAVE:
                        self.save(i, start)
                        saved = start
            finally:
                os.close(fd)
                self.save(i, self.done[i])
        return start

    def finish(self):
        if self.to.is_file() and os.path.samefile(self.part, self.to):     # which os.replace() leaves as they are
            self.part.unlink()
        else:
            os.replace(self.part, self.to)
        self.state.unlink(missing_ok=True)


def link(source, to):
    to.parent.mkdir(parents=True, exist_ok=True)
    if to.is_file() and os.path.samefile(source, to):
        return
    temporary = to.with_name(to.name+'.link')
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError:                                         # another file system
        shutil.copyfile(source, temporary)
    os.replace(temporary, to)


def plan(folder, wanted, record, check, replace, say=print):
    """(what to download, {name: name of a file with the same content} to link, {name: (name, parts)} of those of the
    downloads that are made out of a file that is there and holds some of their parts)."""
    there, missing, others = {}, {}, []
    for name, (_, _, sha, _) in list(record.files.items()):     # of any level that was downloaded before
        if record.known(name) == sha:
            there[sha] = name
    for name, entry in sorted(wanted.items()):
        if 'index' in entry:
            continue
        path, sha = folder/name, entry['sha256']
        if path.is_file():
            found = None if check else record.known(name)
            if found is None and path.stat().st_size == entry['size']:
                say(f'get_weights: reading {name} ({gb(entry["size"])} GB), which is there', file=sys.stderr, flush=True)
                found = sha if verified(path, entry) else False
            if found == sha:
                record.note(name, sha, entry.get('parts'))
                there[sha] = name
                continue
            # What this program has put there may be replaced: another level or a newer revision of the repository.
            if not replace and not (name in record.files and record.known(name)):
                others.append(name)
            there = {s: n for s, n in there.items() if n != name}
        missing[name] = entry
    need(not others, f'these files in {folder} are not those of the repository, and this program has not made them: {", ".join(others[:5])}'
         f'{" ..." if len(others) > 5 else ""}. Say --replace to overwrite them, or choose another --dir')
    links, fetch, first = {}, {}, {}
    for name, entry in missing.items():
        sha = entry['sha256']
        if sha in there:
            links[name] = there[sha]
        elif sha in first:
            links[name] = first[sha]
        else:
            first[sha], fetch[name] = name, entry
    bases, used = {}, set()
    for name, entry in fetch.items():
        if not any('offset' in p for p in entry.get('parts') or ()):
            continue
        for other in [name, *sorted(record.files)]:
            if other not in record.files or record.known(other) is None or record.files[other][0] != entry['size']:
                continue
            kin = record.same(other)
            have = {part for n in kin for part in record.held(n)}
            if not used & set(kin) and grows(have, entry):
                bases[name] = other, have
                used |= set(kin)                            # one new name for one file in one run
                break
    return fetch, links, bases


def get(server, folder, wanted, jobs=4, check=False, replace=False):
    folder.mkdir(parents=True, exist_ok=True)
    record = Record(folder)
    generated = {}                          # the indices of pages, written when the pages are there
    for name, entry in wanted.items():
        if 'index' in entry:
            path, data = folder/name, layer_index(entry, wanted)
            need(replace or not path.is_file() or path.read_bytes() == data or name in record.files and record.known(name),
                 f'{path} is not one that this program has made. Say --replace to overwrite it, or choose another --dir')
            generated[name] = entry
    fetch, links, bases = plan(folder, wanted, record, check, replace)
    downloads = [Download(folder, name, entry) for name, entry in sorted(fetch.items(), key=lambda x: -x[1]['size'])]
    grown = {}                                      # {name of a download: the names that are known to be the same file}
    for d in downloads:
        if d.name in bases:
            other, have = bases[d.name]
            grown[d.name] = [n for n in record.same(other) if record.known(n)]
            d.start_from(folder/other, have)
    total, done = sum(taken(d.entry) for d in downloads), sum(sum(d.done) for d in downloads)
    wanted_bytes = sum(taken(e) for e in wanted.values())
    free = shutil.disk_usage(folder).free
    need(free >= total-done+MARGIN, f'{gb(total-done)} GB are to be downloaded to {folder}, where {gb(free)} GB are free')
    print(f'get_weights: {len(wanted)} files, {gb(wanted_bytes)} GB. To download: {len(downloads)} files, '
          f'{gb(total-done)} GB', file=sys.stderr, flush=True)
    there = record.parts()
    for d in downloads:
        d.prepare(there)
    done = sum(sum(d.done) for d in downloads)
    progress = Progress(total, done)
    for d in downloads:
        d.left = len(d.pieces)
    lock = threading.Lock()

    def one(d, i):
        d.piece(server, i, progress)
        with lock:
            d.left -= 1
            last = not d.left
        if last:
            d.finish()
            for name in grown.get(d.name, ()):
                if name != d.name:
                    record.touch(name)
            record.note(d.name, d.entry['sha256'], d.entry.get('parts'))

    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, d, i) for d in downloads for i in range(len(d.pieces))]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            progress.stop.set()
            for future in futures:
                future.cancel()
            raise
    for name, source in sorted(links.items()):
        link(folder/source, folder/name)
        record.note(name, wanted[name]['sha256'], wanted[name].get('parts'))
    for name, entry in sorted(generated.items()):
        for made, sha in write_index(folder, entry, wanted).items():
            record.note(made, sha)
    return total-done, len(links)


def main(args=None, advice=True):
    """advice: say what a machine profile that is written by hand needs. bin/rapidtt knows where the weights are."""
    p = argparse.ArgumentParser(prog='tools/get_weights.py', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', metavar='MODEL[:LEVEL]')
    p.add_argument('--repo', metavar='ORG/NAME', help='default: Drednauts/rapidtt-MODEL')
    p.add_argument('--cards', type=int, choices=(1, 2, 4), help='of the machine that will run it, of both hosts together')
    p.add_argument('--host', type=int, choices=(0, 1), help='which of two hosts this is: 0 is the first of "hosts" in the machine profile')
    p.add_argument('--front', action='store_true')
    p.add_argument('--spare', action='store_true')
    p.add_argument('--extra', action='append', default=[], metavar='NAME')
    p.add_argument('--dir', type=Path, default=Path.home()/'.local/share/rapidtt')
    p.add_argument('--revision', default='main')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--list', action='store_true')
    p.add_argument('--check', action='store_true')
    p.add_argument('--replace', action='store_true')
    a = p.parse_args(args)
    need(a.front or a.cards, 'say how many cards: --cards 1, 2 or 4, or --front for a machine without cards')
    model, _, level = a.model.partition(':')
    level = level or 'standard'
    server = Server(os.environ.get('HF_ENDPOINT') or 'https://huggingface.co', a.repo or f'{ORG}/rapidtt-{model}', a.revision, token())
    found = manifest(server, safe(model))
    folder = a.dir.expanduser()
    if a.list:
        wanted = select(found, level, a.cards, a.host, a.front, a.spare, Record(folder).levels.get(model, ()), a.extra)
        for name, entry in sorted(wanted.items()):
            print(f'{taken(entry) or "-":>14}  {name}')
        print(f'{len(wanted)} files, {gb(sum(map(taken, wanted.values())))} GB')
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/'.rapidtt-weights.lock', 'w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            need(False, f'another get_weights writes into {folder}')
        record = Record(folder)
        have = record.levels.get(model, [])
        wanted = select(found, level, a.cards, a.host, a.front, a.spare, have, a.extra)
        get(server, folder, wanted, a.jobs, a.check, a.replace)
        if not a.front:
            record = Record(folder)
            record.levels[model] = sorted({*have, level})
            record.save()
    release = folder/'releases'/model
    print(f'\n{model}:{level} is in {folder}, all files checked.')
    if advice:
        print(f'In the machine profile (config/machines/NAME.json):\n  "weights": "{folder}",\n  "releases": {{"{model}": "{release}"}}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nget_weights: stopped. Start the same command again: it goes on where it was', file=sys.stderr)
        sys.exit(130)
