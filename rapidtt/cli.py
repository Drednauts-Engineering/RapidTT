"""The server of RapidTT on the cards of this PC, or of two hosts.

  bin/rapidtt setup [--hosts localhost,you@host2]        the runtime, what this PC lacks, and the description of the machine (machine.json)
  bin/rapidtt get MODEL[:LEVEL] [--cards N]              converted weights (tools/get_weights.py, with its options)
  bin/rapidtt levels MODEL                               which levels of precision fit on the machine
  bin/rapidtt serve MODEL[:LEVEL] [--cards N] [--port 8001] [--hosts A,B] [options of the server and of the engine]
  bin/rapidtt python ...                                 the Python of the runtime, with this tree and the cards (tests, tools/measure)
  bin/rapidtt --version                                  what to name when something goes wrong

--home DIR      where the runtime, the weights and machine.json are. Default: RAPIDTT_HOME, or ~/.local/share/rapidtt
--machine FILE  another description of the machine than HOME/machine.json. Without any file the machine is looked at
--cards N       of all hosts together. Without it: as many as the machine has and the model can use
--hosts A,B     the hosts, the first one is rank 0. "localhost" is this PC, another one is entered with ssh
"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

from rapidtt import __version__, launch
from rapidtt.holders import holders

ROOT = Path(__file__).resolve().parents[1]
STATE = Path.home()/'.local/state/rapidtt/serve'            # the logs of the servers
DEVICES = '/dev/tenstorrent'
V41 = 'deepseek-v4.1-flash-1214'                            # has an engine of its own
COUNTS = (4, 2, 1)                                          # of cards that models run on
GENERATIONS = {2.5: 1, 5: 2, 8: 3, 16: 4, 32: 5, 64: 6}     # of PCIe, by GT/s of a lane
HARDWARE = 'cards', 'pcie', 'gddr_gib', 'ram_gib'           # of a profile: what can be looked at
# What a host has: a line for every card, and the RAM that is free. ROOT: empty, or where a test pretends the files of a host.
PROBE = r'''
root=$1
for d in "$root"/dev/tenstorrent/*; do
    n=${d##*/}
    case $n in ''|*[!0-9]*) continue ;; esac
    s="$root/sys/class/tenstorrent/tenstorrent!$n"
    printf 'card|%s|%s|%s|%s|%s\n' "$n" "$(cat "$s/device/current_link_speed" 2>/dev/null)" "$(cat "$s/device/current_link_width" 2>/dev/null)" \
        "$(cat "$s/tt_card_type" 2>/dev/null)" "$(cat "$s/device/iommu_group/type" 2>/dev/null)"
    [ -r "$d" ] && [ -w "$d" ] || echo "closed|$n"
done
sed -n -e 's/^MemTotal: *\([0-9]*\) kB.*/total|\1/p' -e 's/^MemAvailable: *\([0-9]*\) kB.*/ram|\1/p' "$root/proc/meminfo"
command -v tt-smi >/dev/null && echo tt-smi || :
'''
# What still runs in the directory of a rank: it gets SECONDS to end, then SIGTERM, then SIGKILL. Says who did not end by itself.
LEFT = r'''
there() { for p in /proc/[0-9]*; do [ "$(readlink "$p/cwd" 2>/dev/null)" != "$1" ] || echo "${p#/proc/}"; done; }
dir=$(readlink -f "$1")
i=0
while [ -n "$(there "$dir")" ] && [ "$i" -lt "$2" ]; do sleep 1; i=$((i+1)); done
for signal in TERM KILL; do
    left=$(there "$dir")
    [ -n "$left" ] || break
    echo "SIG$signal" $left
    kill -$signal $left 2>/dev/null || :
    sleep 5
done
'''
# Ends as the server would if it cannot run so: the engine, on this description of the machine, and the options of the HTTP frontend.
ASK = '''import argparse, json, sys
engine, server = json.loads(sys.argv[1])
from rapidtt.serve_worker import check
check([*engine, '--rank', '0'])
if server is not None:
    import rapidtt.server                               # which needs packages of the runtime
    from rapidtt.server_args import add_server_args
    p = argparse.ArgumentParser(prog='bin/rapidtt serve', allow_abbrev=False)
    add_server_args(p)
    p.parse_args(server)
'''
# A line of the ranks while they start -> what has happened.
STEPS = (('paged_kv=True', 'loading the weights'), ('packed_budget_bytes=', 'the experts have their places'), ('resident_bytes=', 'the weights are loaded'),
         ('draft formats=', 'the draft model is loaded'), ('batch_warmed=', 'the programs are recorded'), ('"ev": "ready"', 'a rank is ready'))


def say(text):
    try:
        print(f'rapidtt: {text}', file=sys.stderr, flush=True)
    except OSError:                                         # the terminal is gone, and the server has to end as it should
        pass


def die(text):
    raise SystemExit(f'rapidtt: {text}')


def on(host, script, *args, timeout=60, **kwargs):
    """Run a script of sh on a host, with these arguments."""
    kwargs.setdefault('stdin', subprocess.DEVNULL)
    return subprocess.run([*launch.to(host), shlex.join(['sh', '-c', script, 'rapidtt', *map(str, args)])], capture_output=True, timeout=timeout, **kwargs)


# ---- the machine -----------------------------------------------------------------------------------------------------------------
def probe(host, root=''):
    """What a host has: {cards: [numbers], pcie: {number: [generation, lanes]}, types, iommu, closed, ram_gib, tt_smi}."""
    done = on(host, PROBE, root)
    if done.returncode:
        die(f'cannot enter {host}: {done.stderr.decode(errors="replace").strip()[-300:]}\n  ssh {host} true    has to work without a question')
    seen = dict(cards=[], pcie={}, types={}, iommu={}, closed=[], ram_gib=0, total_gib=0, tt_smi=False)
    for line in done.stdout.decode(errors='replace').splitlines():
        kind, *rest = line.split('|')
        if kind == 'card':
            n, speed, width, type_, iommu = rest
            n = int(n)
            seen['cards'].append(n)
            gts = float(speed.split()[0]) if speed[:1].isdigit() else 0
            seen['pcie'][n] = [GENERATIONS.get(int(gts) if gts.is_integer() else gts, 4), int(width or 16)]
            seen['types'][n], seen['iommu'][n] = type_, iommu
        elif kind == 'closed':
            seen['closed'].append(int(rest[0]))
        elif kind == 'ram':
            seen['ram_gib'] = int(rest[0]) >> 20
        elif kind == 'total':
            seen['total_gib'] = int(rest[0]) >> 20
        elif kind == 'tt-smi':
            seen['tt_smi'] = True
    seen['cards'].sort()
    return seen


def hardware(seen):
    """The hardware of a profile, from what probe() saw on every host: what the weakest of them has."""
    cards = min(len(s['cards']) for s in seen)
    pcie = [min((s['pcie'].get(s['cards'][i], [4, 16]) for s in seen), key=lambda g: g[1]*2**g[0]) for i in range(cards)]
    types = [t for s in seen for t in s['types'].values()]
    return dict(cards=cards, pcie=pcie, gddr_gib=28 if any(t.startswith('p100') for t in types) else 32, ram_gib=min(s['ram_gib'] for s in seen))


def models():
    return sorted(p.stem for p in (ROOT/'config/models').glob('*.json'))


def paths(home):
    """Where a profile of bin/rapidtt says that things are."""
    names = [*models(), 'muse-glimmer-1.5-dflash2']
    return dict(runtime=str(home/'runtime'), weights=str(home), releases={name: str(home/'releases'/name) for name in names})


def differences(said, seen):
    """A line for every item of the hardware in which a profile is not what was seen."""
    out = []
    if said['cards'] != seen['cards']:
        out.append(f'cards: the file says {said["cards"]} on a host, it has {seen["cards"]}')
    if said.get('pcie', seen['pcie'])[:seen['cards']] != seen['pcie'][:said['cards']]:
        out.append(f'pcie: the file says {said.get("pcie")}, the slots are {seen["pcie"]} ([generation, lanes])')
    if said['gddr_gib'] != seen['gddr_gib']:
        out.append(f'gddr_gib: the file says {said["gddr_gib"]}, the cards have {seen["gddr_gib"]}')
    if abs(said['ram_gib']-seen['ram_gib']) > 4:
        out.append(f'ram_gib: the file says {said["ram_gib"]} GiB are free, now {seen["ram_gib"]} GiB are')
    return out


class Machine:
    """The description that the server gets: that of a file where there is one, else what the hosts show.

    profile  as in config/machines/: hosts, cards, pcie, gddr_gib, ram_gib, runtime, weights, releases
    seen     of every host, what probe() says
    file     where the profile is from, None: from the hosts alone"""
    def __init__(self, home, file=None, hosts=None, look=None):
        self.home = home
        default = home/'machine.json'
        self.file = Path(file) if file else default if default.is_file() else None
        said = {}
        if self.file:
            try:
                said = json.loads(self.file.read_text())
            except (OSError, ValueError) as exc:
                die(f'{self.file}: {exc}')
        self.hosts = hosts or said.get('hosts') or ['localhost']
        if not 1 <= len(self.hosts) <= 2 or len(set(self.hosts)) != len(self.hosts):
            die(f'one or two hosts, not {",".join(self.hosts)}')
        self.seen = [(look or probe)(host) for host in self.hosts]
        for host, seen in zip(self.hosts, self.seen):
            if not seen['cards']:
                die(f'{host} has no /dev/tenstorrent/*: is there a card, and is the driver (TT-KMD) loaded?')
        now = hardware(self.seen)
        if said.get('hosts') != self.hosts:                  # the hardware in the file is that of other hosts
            said = {k: v for k, v in said.items() if k not in HARDWARE}
        self.notes = differences(now | said, now) if any(k in said for k in HARDWARE) else []
        self.profile = dict(hosts=self.hosts) | now | paths(home) | {k: v for k, v in said.items() if k not in ('hosts', 'measured', 'speed')}

    def numbers(self, visible=None):
        """The numbers of the cards that every host can give: those of TT_VISIBLE_DEVICES, or all, and so many as the profile says."""
        have = self.seen[0]['cards']
        for seen in self.seen[1:]:
            have = [n for n in have if n in seen['cards']]
        if visible:
            have = [n for n in map(int, visible.split(',')) if n in have]
        if self.profile['cards'] > min(len(s['cards']) for s in self.seen):
            die(f'cards: {self.file} says {self.profile["cards"]} on a host, it has {min(len(s["cards"]) for s in self.seen)}')
        return have[:self.profile['cards']]


def of_file(path):
    """What probe() would say on the machine that a file describes. levels estimates for it, also on a PC without cards."""
    try:
        said = json.loads(Path(path).read_text())
        cards = list(range(said['cards']))
        return lambda host: dict(cards=cards, pcie={n: [4, 16] for n in cards}, types={}, iommu={}, closed=[], ram_gib=said['ram_gib'],
                                 total_gib=said['ram_gib'], tt_smi=True)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        die(f'{path} does not describe a machine: {exc!r}')


def layout(model, cards, hosts):
    """(ranks, cards of each) for so many cards on so many hosts. A process of DeepSeek V4.1 has two cards at most."""
    if hosts == 1 and cards == 4 and model == V41:
        return 2, 2
    return hosts, cards//hosts


def counts(cards, hosts, per_host):
    """The numbers of cards to try, the best first. cards: what was asked for, or None."""
    good = [n for n in COUNTS if n % hosts == 0 and n//hosts <= per_host]
    if cards is None:
        return good
    if cards not in good:
        die(f'--cards {cards} cannot be: a model runs on 1, 2 or 4 cards, the same number on every host, and there ' +
            (f'are {per_host} on each of the {hosts} hosts' if hosts > 1 else f'is only {per_host} here' if per_host == 1 else f'are {per_host} here'))
    return [cards]


# ---- the tree on the hosts -----------------------------------------------------------------------------------------------------
def freeze(folder, active, profile, more=('tools/measure',)):
    """source.tar in a folder: this tree, described by these. Its digest."""
    from tools import native, ttsnapshot
    for name in ('source.tar', 'candidate.sha256'):
        (folder/name).unlink(missing_ok=True)
    changed = {'config/active.json': json.dumps(active).encode(), 'config/machines/local.json': json.dumps(profile).encode()}
    return ttsnapshot.freeze(folder, ROOT, [native.library(ROOT)], more, changed)


def stage(host, folder, digest, path, runtime, cache=''):
    """Put the tree of a folder on a host, into `path`, which is not there."""
    line = f'mkdir -p {shlex.quote(str(Path(path).parent))} && ' + shlex.join(['sh', '-c', launch.STAGE, 'stage', str(path), str(runtime), digest, str(cache)])
    with (folder/'source.tar').open('rb') as data:
        done = subprocess.run([*launch.to(host), line], stdin=data, capture_output=True, timeout=600)
    if done.returncode:
        die(f'cannot put the engine on {host}: {done.stderr.decode(errors="replace").strip()[-600:]}')


class Front:
    """A copy of this tree on this PC that runs on the Python of the runtime: the HTTP frontend, and what asks the engine whether it can run."""
    def __init__(self, machine, folder, active):
        self.runtime = Path(machine.profile['runtime'])
        if not (self.runtime/'python').is_file():
            die(f'{self.runtime} is not there: bin/rapidtt setup')
        self.profile = machine.profile
        self.path = machine.home/f'run/front-{os.getpid()}'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(self.path, ignore_errors=True)
        digest = freeze(folder, active, self.profile, ('tools',))
        stage('localhost', folder, digest, self.path, self.runtime)

    def describe(self, active):
        (self.path/'config/active.json').write_text(json.dumps(active))

    def python(self, *args, **kwargs):
        return subprocess.run([str(self.path/'python'), '-B', *args], stdin=subprocess.DEVNULL, text=True, **kwargs)

    def close(self):
        shutil.rmtree(self.path, ignore_errors=True)


def ask(front, active, engine, server=None, visible=None):
    """What keeps the engine of this description from running with these options, or None."""
    front.describe(active)
    env = dict(os.environ)
    if visible is not None:
        env['TT_VISIBLE_DEVICES'] = visible
    done = front.python('-c', ASK, json.dumps([engine, server]), capture_output=True, timeout=600, env=env)
    return None if not done.returncode else done.stderr.strip() or f'the check ended with {done.returncode}'


def levels_of(model):
    return sorted(p.stem for p in (ROOT/f'config/precision/{model}').glob('*.json'))


def model_of(text):
    model, _, level = text.partition(':')
    if model not in models():
        die(f'there is no model {model}: {", ".join(models())}')
    level = level or 'standard'
    if level not in levels_of(model):
        die(f'{model} has no level {level}: {", ".join(levels_of(model))}')
    return model, level


# ---- serve ---------------------------------------------------------------------------------------------------------------------
def split_options(rest):
    """(options of the engine, options of the HTTP frontend). "--name value" becomes "--name=value"."""
    joined = []
    for word in rest:
        if joined and not word.startswith('-') and joined[-1].startswith('--') and '=' not in joined[-1]:
            joined[-1] += '='+word
        else:
            joined.append(word)
    engine = [o for o in joined if launch.SERVE_ENGINE_OPTION.fullmatch(o)]
    return engine, [o for o in joined if o not in engine]


def hint(model, level, cards, host=None):
    return f'bin/rapidtt get {model}{"" if level == "standard" else ":"+level} --cards {cards}'+('' if host is None else f' --host {host}')


class Plan:
    """What a server is made of: the model, the cards of every rank, and what both get to know."""
    def __init__(self, args, rest, machine, front):
        model, level = model_of(args.model)
        engine, server = split_options(rest)
        if launch.serve_layout(engine)[0] > 32:
            die('--batch cannot exceed 32: a step has at most 32 rows')
        nhosts = len(machine.hosts)
        numbers = machine.numbers(os.environ.get('TT_VISIBLE_DEVICES'))
        if not numbers:
            die('no card is left by TT_VISIBLE_DEVICES')
        why = None                      # that of the most cards, with which it is most likely to run
        for n in counts(args.cards, nhosts, len(numbers)):
            lacks = self._try(args, machine, front, model, level, n, numbers, list(engine), server)
            if lacks is None:
                return
            why = why or lacks
        if engine and any(self._try(args, machine, front, model, level, n, numbers, [], server) is None for n in counts(args.cards, nhosts, len(numbers))):
            die(why)                    # the options ask for too much, and not the model
        fits = []
        for other in levels_of(model):
            for n in counts(args.cards, nhosts, len(numbers)):
                if other != level and self._try(args, machine, front, model, other, n, numbers, list(engine), server) is None:
                    fits.append(f'{model}:{other} on {n}')
                    break
        die(f'{why}\n{model}:{level} cannot run here. ' + (f'What can: {", ".join(fits)} card(s)' if fits else 'No level of it can (bin/rapidtt levels '+model+')'))

    def _try(self, args, machine, front, model, level, n, numbers, engine, server):
        ranks, each = layout(model, n, len(machine.hosts))
        active = dict(model=model, precision=level, machine='local', layout=f'{ranks}x{each}')
        per_host = n//len(machine.hosts)
        used = numbers[:per_host]
        total = len(machine.seen[0]['cards'])

        def see(chunked, options):
            batch, slot, flags = launch.serve_layout(options, server)
            frontend = launch.serve_frontend_args(['--host', args.host, '--port', str(args.port)], os.devnull, (batch, slot, flags), server)
            if why := ask(front, active, flags, frontend, visible=','.join(map(str, used[:each]))):
                raise ValueError(why)
        try:
            launch.without_chunks(see, engine, say)
        except ValueError as exc:
            return str(exc)
        self.model, self.level, self.cards, self.active = model, level, n, active
        self.layout, self.server = launch.serve_layout(engine, server), server
        self.ranks = []                                      # (host, its cards, which of them it sees: None for all)
        for rank in range(ranks):
            host = rank if ranks == len(machine.hosts) else 0
            own = used[:each] if ranks == len(machine.hosts) else used[rank*each:(rank+1)*each]
            self.ranks.append((machine.hosts[host], own, None if len(own) == total else ','.join(map(str, own))))
        return None


def open_cards(host, cards, runtime):
    """[(card, pid, command)] of those who have one of these cards of a host open (rapidtt/holders.py)."""
    if host == 'localhost':
        return holders(cards, DEVICES)
    source = (ROOT/'rapidtt/holders.py').read_text()+'\nimport json, sys\nprint(json.dumps(holders(sys.argv[2:], sys.argv[1])))\n'
    done = on(host, 'cd "$1" && shift && exec ./python -B -c "$@"', runtime, source, DEVICES, *cards)
    if done.returncode:
        die(f'cannot see who has the cards of {host}: {done.stderr.decode(errors="replace").strip()[-300:]}')
    return json.loads(done.stdout)


def check_free(plan, machine):
    """Stop if a process has one of the cards. Nothing is reset or ended. Memory that the killed have left behind goes."""
    for host in dict.fromkeys(h for h, _, _ in plan.ranks):
        cards = sorted({n for h, own, _ in plan.ranks if h == host for n in own})
        on(host, launch.SWEEP+'sweep /dev/shm')
        if who := [w for w in open_cards(host, cards, machine.profile['runtime']) if Path(w[2].split()[0]).name != 'tt-smi']:
            lines = ''.join(f'\n  card {card}: process {pid}  {command}' for card, pid, command in who)
            die(f'cards of {host} are in use. Nothing was started:{lines}')


def check_there(plan, machine):
    """The runtime and the weights on the hosts of the ranks, and the tokenizer here."""
    release = Path(machine.profile['releases'].get(plan.model, ''))
    if not release.is_dir():
        die(f'the tokenizer of {plan.model} is not in {release}: {hint(plan.model, plan.level, plan.cards, 0 if len(machine.hosts) > 1 else None)}')
    for i, host in enumerate(machine.hosts):
        runtime, weights = machine.profile['runtime'], Path(machine.profile['weights'])
        if on(host, 'test -x "$1/python"', runtime).returncode:
            die(f'{host} has no runtime in {runtime}. On {host}, in a copy of this repository:\n  bin/rapidtt setup --home {machine.home}')
        # DeepSeek V4.1 has its files in folders by what is in them, and the engine says which one it lacks.
        if plan.model != V41 and on(host, 'test -d "$1"', weights/plan.model/plan.level).returncode:
            command = hint(plan.model, plan.level, plan.cards, i if len(machine.hosts) > 1 else None)
            die(f'{host} has no weights in {weights/plan.model/plan.level}. On {host}:\n  {command} --home {machine.home}')


def lock_cards(home, plan):
    """One server at a time starts on a card of this PC and lives there. The locks, to be kept."""
    locks = []
    for n in sorted({n for h, own, _ in plan.ranks if h == 'localhost' for n in own}):
        f = (home/f'run/card{n}.lock').open('w')
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            die(f'another bin/rapidtt has card {n}')
        locks.append(f)
    return locks


class Progress:
    """Says while the server starts what the ranks have done, in the words of STEPS, and whether kernels are being compiled."""
    def __init__(self, trace, caches, first):
        """caches: the folders of compiled kernels of the ranks on this PC. They grow while TT-Metal compiles. first: nothing like this server has
        been ready before."""
        self.trace, self.caches, self.start = trace, caches, time.monotonic()
        self.read, self.last, self.said, self.counted, self.looked, self.done = 0, 'opening the cards', self.start, self.kernels(), self.start, set()
        say('starting the engine: it opens the cards, reads the weights and prepares its programs')
        if first:
            say('this is the first start of this model and level on these cards, so their programs (kernels) are compiled: a few minutes. '
                'Later starts are much faster')

    def kernels(self):
        return sum(len(files) for folder in self.caches for _, _, files in os.walk(folder))

    def look(self):
        try:
            with self.trace.open(errors='replace') as f:
                f.seek(self.read)
                new = f.read()
                self.read = f.tell()
        except OSError:
            new = ''
        now = time.monotonic()
        for line in new.splitlines():
            done = next((what for mark, what in STEPS if mark in line), None)
            if 'rank=' in line and ' loaded in ' in line:                                   # of the models on nn/, which say it all in one line
                done = 'the engine is ready: loaded in ' + line.partition(' loaded in ')[2].partition(' and recorded in ')[0]
            if done and done not in self.done:                      # two ranks say the same
                self.done.add(done)
                self.last, self.said = done, now
                say(f'{now-self.start:4.0f} s  {done}')
        if now-self.said > 15:
            count = self.kernels() if now-self.looked > 10 else self.counted
            compiling, self.counted, self.looked, self.said = count > self.counted, count, now, now
            say(f'{now-self.start:4.0f} s  ' + ('compiling kernels' if compiling else
                                               'reading the weights and preparing' if self.last == 'opening the cards' else f'still starting ({self.last})'))


def port_is_taken(host, port):
    try:
        socket.create_connection((launch.serve_address(host), port), timeout=2).close()
    except OSError:
        return False
    return True


def reset_lines(plan, machine, folder):
    """After an end that was not clean: open the cards in fresh processes, and say what to type if that does not work."""
    broken = []
    for host in dict.fromkeys(h for h, _, _ in plan.ranks):
        cards = sorted({n for h, own, _ in plan.ranks if h == host for n in own})
        say(f'the server did not end as it should: checking the cards {", ".join(map(str, cards))} of {host}')
        script = 'cd "$1" && shift && export TT_VISIBLE_DEVICES="$1" && check=$2 && shift 2 && exec timeout -k 5 150 ./python -B -c "$check" "$@"'
        done = on(host, script, machine.profile['runtime'], ','.join(map(str, cards)), launch.CHECK, *cards, timeout=200)
        if done.returncode:
            broken.append((host, cards))
            with (folder/'cards.log').open('ab') as f:
                f.write(f'{host}: the check ended with {done.returncode}\n'.encode()+done.stdout+done.stderr)
    if broken:
        both = ' on both hosts at the same time (the links between them need it)' if len(machine.hosts) > 1 else ''
        broken = [(h, sorted({n for x, own, _ in plan.ranks if x == h for n in own})) for h, _, _ in plan.ranks] if both else broken
        say(f'the cards do not work. Make sure first that no other process uses them, then reset them{both}:')
        for host, cards in dict(broken).items():
            say(f'  {"" if host == "localhost" else f"ssh {host} "}tt-smi -r {" ".join(map(str, cards))}')
    else:
        say('the cards work')


def serve(args, rest):
    machine = Machine(args.home, args.machine, args.hosts.split(',') if args.hosts else None)
    for note in machine.notes:
        say(f'{machine.file}: {note}')
    if port_is_taken(args.host, args.port):
        die(f'something listens on port {args.port} of {args.host} already (--port)')
    run_id = f'{time.strftime("%Y%m%d-%H%M%S")}-{args.model.replace(":", "-")}-{os.getpid()}'
    folder = STATE/run_id
    folder.mkdir(parents=True)
    front = Front(machine, folder, dict(model=model_of(args.model)[0], precision=model_of(args.model)[1], machine='local', layout='1x1'))
    stop = threading.Event()
    try:
        plan = Plan(args, rest, machine, front)
        check_there(plan, machine)
        check_free(plan, machine)                             # it names who has a card. The lock is for who starts at the same time
        locks = lock_cards(args.home, plan)
        say(f'version {__version__}, an alpha version')
        say(f'{plan.model} ({plan.level}) on {plan.cards} card{"s"*(plan.cards > 1)}' +
            (f' of {" and ".join(machine.hosts)}' if machine.hosts != ['localhost'] else ''))
        # A closed terminal sends SIGHUP. Under nohup, which ignores it, the server goes on.
        heard = [s for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP) if s != signal.SIGHUP or signal.getsignal(s) != signal.SIG_IGN]
        with launch.stop_signals(stop, heard):
            code = run_server(args, machine, plan, front, folder, run_id, stop)
        del locks
        return code
    finally:
        front.close()
        for name in ('source.tar', 'candidate.sha256'):
            (folder/name).unlink(missing_ok=True)
        if any(folder.iterdir()):
            say(f'logs: {folder}')
        else:
            folder.rmdir()


def _use_direct_backend(plan, env=None):
    env = os.environ if env is None else env
    if env.get('RAPIDTT_SUBPROCESS_WORKER') == '1':
        return False
    if len(plan.ranks) != 1 or plan.ranks[0][0] != 'localhost':
        return False
    return not plan.model.startswith(('mistral-5-', 'deepseek-v4.1-'))


def run_server(args, machine, plan, front, folder, run_id, stop):
    runtime = machine.profile['runtime']
    digest = freeze(folder, plan.active, machine.profile)
    places = []
    for rank, (host, own, _) in enumerate(plan.ranks):
        # A path that stays the same, so that TT-Metal finds its compiled kernels again. Ranks and servers beside each other have their own.
        places.append((host, f'{machine.home}/run/rapidtt-run-{own[0]}', f'{machine.home}/cache/card{own[0]}'))
    for host, path, _ in places:
        on(host, 'rm -rf -- "$1"', path)
    with ThreadPoolExecutor(len(places)) as pool:
        list(pool.map(lambda p: stage(p[0], folder, digest, p[1], runtime, p[2]), places))
    if stop.is_set():
        return 130
    direct = _use_direct_backend(plan)
    address = ['--host', args.host, '--port', str(args.port)]
    if direct:
        worker_path = places[0][1]
        visible = plan.ranks[0][2]
        spec = dict(direct=True, worker_args=[*plan.layout[2], '--rank', '0'],
                    trace=str(folder/'serve.trace'), result=str(folder/'serve.json'),
                    server_args=launch.serve_frontend_args(address, str(folder/'server.log'), plan.layout, plan.server),
                    startup_timeout=launch.SERVE_START_TIMEOUT, stop_timeout=launch.SERVE_STOP_TIMEOUT,
                    info=dict(job=run_id, hosts=machine.hosts))
        proc_env = dict(os.environ, NUMPY_MADVISE_HUGEPAGE='0',
                        TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=f'RAPIDTT_MEASURE=probe timeout 60 {worker_path}/python -W ignore -B -m tools.measure.stuck </dev/null >&2')
        if visible is not None:
            proc_env['TT_VISIBLE_DEVICES'] = visible
        proc_cmd = [str(Path(worker_path)/'python'), '-B', '-c', launch.SERVE_FRONTEND, str(folder/'serve.spec')]
        proc_cwd = worker_path
    else:
        commands = []
        for rank, ((host, path, _), (_, _, visible)) in enumerate(zip(places, plan.ranks)):
            argv = launch.serve_worker_argv(path, rank, plan.layout, len(places))
            if visible is not None:
                argv = ['env', f'TT_VISIBLE_DEVICES={visible}', *argv]
            commands.append([*launch.to(host), 'exec '+shlex.join(argv)])
        spec = dict(commands=commands, control=launch.serve_control_argv(launch.to(places[-1][0]), places[-1][1]),
                    trace=str(folder/'serve.trace'), result=str(folder/'serve.json'),
                    server_args=launch.serve_frontend_args(address, str(folder/'server.log'), plan.layout, plan.server),
                    startup_timeout=launch.SERVE_START_TIMEOUT, stop_timeout=launch.SERVE_STOP_TIMEOUT, info=dict(job=run_id, hosts=machine.hosts))
        proc_env = None
        proc_cmd = [str(front.path/'python'), '-B', '-c', launch.SERVE_FRONTEND, str(folder/'serve.spec')]
        proc_cwd = front.path
    (folder/'serve.spec').write_text(json.dumps(spec, indent=1))
    front.describe(plan.active)
    name = launch.serve_address(args.host)
    url = f'http://[{name}]:{args.port}' if ':' in name else f'http://{name}:{args.port}'
    if name not in ('127.0.0.1', '::1', 'localhost') and not os.environ.get('RAPIDTT_API_KEY') and not any(o.startswith('--api-key') for o in plan.server):
        say('anybody who reaches this port can use the server: set RAPIDTT_API_KEY')
    with (folder/'frontend.log').open('xb') as log:
        server = subprocess.Popen(proc_cmd, cwd=proc_cwd, env=proc_env,
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=launch.pdeathsig)
    ready = False
    # A file for every kind of server that has been ready on these cards.
    mark = machine.home/f'cache/ready-{plan.model}-{plan.level}-{"-".join(str(n) for _, own, _ in plan.ranks for n in own)}-{len(machine.hosts)}'
    try:
        progress = Progress(folder/'serve.trace', [f'{cache}/tt-metal-cache' for host, _, cache in places if host == 'localhost'], not mark.exists())
        while not ready and server.poll() is None and not stop.wait(1):
            progress.look()
            health, ready = launch.serve_ready(url, run_id)
        if ready:
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.touch()
            about = json.loads(health[1])
            try:
                print(f'ready: {url}/v1  model {about["model"]}  context {about["context_length"]}  ({time.monotonic()-progress.start:.0f} s). '
                      'Ctrl-C stops it.', flush=True)
            except OSError:
                pass
            while server.poll() is None and not stop.wait(1):
                pass
    finally:
        asked = stop.is_set()
        if server.poll() is None:
            say('stopping the server')
            server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=launch.SERVE_STOP_TIMEOUT+180)
        except subprocess.TimeoutExpired:
            say('the server does not stop: it is killed')
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
        result = settle(plan, machine, places, folder)
    if asked and result['clean']:
        say('stopped. The cards are free')
        return 0
    if not asked:
        say(f'the server ended by itself: {result["why"]}')
        for name in ('frontend.log', 'serve.trace'):
            if (folder/name).is_file() and (tail := (folder/name).read_bytes()[-1500:].decode(errors='replace').strip()):
                say(f'the end of {name}:\n{tail}')
    return 1


def settle(plan, machine, places, folder):
    """After the server: nothing of it may run on, and the cards must be usable. {clean, why}."""
    try:
        result = json.loads((folder/'serve.json').read_text())
    except (OSError, ValueError):
        result = {}
    started = (folder/'serve.trace').is_file() and result.get('ranks_started', True)
    killed = []
    for host, path, _ in dict.fromkeys(places):
        try:
            done = on(host, LEFT, path, 30, timeout=120)
            killed += [f'{host}: {line}' for line in done.stdout.decode(errors='replace').splitlines()]
        except subprocess.TimeoutExpired:
            killed.append(f'{host} does not answer')
    if killed:
        say('processes of the server had to be ended: ' + '; '.join(killed))
    codes = result.get('exit_codes')
    trace = (folder/'serve.trace').read_bytes() if started else b''
    hung = any(mark in trace for mark in launch.HANGS)
    bad = started and (hung or bool(killed) or not isinstance(codes, list) or len(codes) != len(places)
                       or any(type(c) is not int or not 0 <= c < 128 or c == 124 for c in codes))
    clean = not bad and (not started or (bool(result.get('teardown', {}).get('graceful')) and not any(codes)))
    if bad or started and not clean:
        reset_lines(plan, machine, folder)
    else:
        for host, path, _ in places:
            on(host, 'rm -rf -- "$1"', path)
    why = result.get('dead') or result.get('error') or (f'the ranks exited {codes}' if codes else 'see the logs')
    return dict(clean=clean, why=why)


# ---- setup, get, levels, python ------------------------------------------------------------------------------------------------
def setup(args):
    profile_file = Path(args.machine) if args.machine else args.home/'machine.json'
    hosts = args.hosts.split(',') if args.hosts else None
    if hosts is None and profile_file.is_file():
        hosts = json.loads(profile_file.read_text()).get('hosts')
    hosts = hosts or ['localhost']
    lacks = []
    if platform.machine() != 'x86_64':
        die(f'TT-NN needs x86-64, this is {platform.machine()}')
    if tools := [name for name in ('cmake', 'c++') if not shutil.which(name)]:
        lacks.append(f'{" and ".join(tools)} are not in PATH: sudo apt install -y g++ cmake make')
    seen = [probe(host) for host in hosts]
    for host, s in zip(hosts, seen):
        if not s['cards']:
            lacks.append(f'{host}: no /dev/tenstorrent/*. Install the driver (TT-KMD): https://docs.tenstorrent.com/getting-started/manual-software-install.html')
        if s['closed']:
            lacks.append(f'{host}: you may not open the card(s) {s["closed"]}: sudo usermod -aG tenstorrent $USER, and log in again')
        if off := [n for n in s['cards'] if not s['iommu'][n].startswith('DMA')]:
            lacks.append(f'{host}: the IOMMU is off or lets everything pass, and the card(s) {off} cannot read the RAM: switch it on in the BIOS, '
                         'and take iommu=pt off the kernel command line (docs/build.md)')
        if s['cards'] and not s['tt_smi']:
            lacks.append(f'{host}: tt-smi is not in PATH: nobody could reset a card that hangs (pip install tt-smi)')
    args.home.mkdir(parents=True, exist_ok=True)
    runtime = args.home/'runtime'
    if (runtime/'python').is_file():
        done = subprocess.run([str(runtime/'python'), '-c', 'import numpy, tokenizers, PIL.Image'], capture_output=True)
        if done.returncode:
            lacks.append(f'{runtime} lacks a package of this version: rm -rf {runtime}, and run setup again')
        else:
            say(f'the runtime is in {runtime}')
    else:
        say(f'making the runtime in {runtime} (1.1 GB, 280 MB of it are fetched)')
        if subprocess.run([str(ROOT/'tools/build-runtime'), str(runtime)]).returncode:
            die('tools/build-runtime failed: what it says above has to be mended first')
    for host in hosts:
        if host != 'localhost' and on(host, 'test -x "$1/python"', runtime).returncode:
            lacks.append(f'{host}: no runtime in {runtime}. On {host}, in a copy of this repository: bin/rapidtt setup --home {args.home}')
    for line in lacks:
        say(line)
    if all(s['cards'] for s in seen):
        now = dict(hosts=hosts) | hardware(seen) | paths(args.home)
        if profile_file.is_file():
            said = json.loads(profile_file.read_text())
            found = [f'hosts: the file says {said.get("hosts")}, not {hosts}'] if said.get('hosts') != hosts else differences(now | said, now)
            say(f'{profile_file} is there and stays as it is' + ('' if found else ', and it agrees with the machine'))
            for line in found:
                say(f'  {line}')
        else:
            profile_file.parent.mkdir(parents=True, exist_ok=True)
            profile_file.write_text(json.dumps(now, indent=2)+'\n')
            say(f'wrote {profile_file}: {len(hosts)} host(s), {now["cards"]} card(s) each, {now["ram_gib"]} GiB of RAM free. Edit it if that is not so')
            if now['ram_gib'] < .9*min(s.get('total_gib', 0) for s in seen):
                say(f'ram_gib is what is free now, of {min(s["total_gib"] for s in seen)} GiB: if something else runs, write the free RAM of an idle machine there')
    say('something is missing (see above)' if lacks else 'ready. Next: bin/rapidtt get qwen4-35b-a3b')
    return 1 if lacks else 0


def get(args, rest):
    from tools import get_weights
    if not rest:
        rest = ['--help']
    profile = Path(args.machine) if args.machine else args.home/'machine.json'
    said = json.loads(profile.read_text()) if profile.is_file() else {}
    given = {word.partition('=')[0] for word in rest}
    if '--help' not in given and '-h' not in given:
        if '--dir' not in given:
            rest += ['--dir', said.get('weights') or str(args.home)]
        hosts = said.get('hosts') or ['localhost']
        if not given & {'--cards', '--front'}:
            have = said.get('cards') or len(probe('localhost')['cards'])
            rest += ['--cards', str(next((n for n in COUNTS if n % len(hosts) == 0 and n//len(hosts) <= have), 1))]
        if len(hosts) > 1 and 'localhost' in hosts and not given & {'--host', '--front'}:
            rest += ['--host', str(hosts.index('localhost'))]
    return get_weights.main(rest, advice=False)


def levels(args, rest):
    if rest or args.model not in models():
        die(f'bin/rapidtt levels MODEL [--cards N]: {", ".join(models())}')
    machine = Machine(args.home, args.machine, args.hosts.split(',') if args.hosts else None, look=of_file(args.machine) if args.machine else None)
    for note in () if args.machine else machine.notes:
        say(f'{machine.file}: {note}')
    if args.cards:
        if args.cards % len(machine.hosts):
            die(f'--cards {args.cards} on {len(machine.hosts)} hosts')
        machine.profile['cards'] = args.cards//len(machine.hosts)
    machine.profile['measured'] = '../measured.json'
    cards = next((n for n in counts(None, len(machine.hosts), machine.profile['cards'])), 1)
    ranks, each = layout(V41, cards, len(machine.hosts))
    active = dict(model=V41, precision='standard', machine='local', layout=f'{ranks}x{each}')                # tools/levels.py: show()
    folder = STATE/f'levels-{os.getpid()}'
    folder.mkdir(parents=True)
    try:
        front = Front(machine, folder, active)
        try:
            code = 'import sys; from tools import levels; print(levels.show(*sys.argv[1:]))'
            return front.python('-c', code, args.model, str(front.path/'config/machines/local.json'), cwd=front.path).returncode
        finally:
            front.close()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def any_card(host):
    """probe(), and one card for a host that has none, for a description needs one: what needs no card, like tools.convert, runs on such a PC, too."""
    seen = probe(host)
    return seen if seen['cards'] else seen | dict(cards=[0], pcie={0: [4, 16]}, pretended=True)


def python(args, rest):
    """The Python of the runtime, in the caller's directory. Imports use the copy whose config/active.json names this machine."""
    machine = Machine(args.home, args.machine, args.hosts.split(',') if args.hosts else None, look=any_card)
    active = json.loads((ROOT/'config/active.json').read_text()) | dict(machine='local')
    profile = machine.profile
    if not (Path(profile['runtime'])/'python').is_file():
        die(f'{profile["runtime"]} is not there: bin/rapidtt setup')
    (args.home/'run').mkdir(parents=True, exist_ok=True)
    for i in range(16):
        lock = (args.home/f'run/python{i}.lock').open('w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            lock.close()
    else:
        die('16 of bin/rapidtt python run already')
    path, folder = args.home/f'run/rapidtt-run-python{i}', STATE/f'python-{os.getpid()}'
    folder.mkdir(parents=True)
    shutil.rmtree(path, ignore_errors=True)
    try:
        digest = freeze(folder, active, profile, ('tools',))
        stage('localhost', folder, digest, path, profile['runtime'], args.home/'cache/python')
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    (ROOT/'build').mkdir(exist_ok=True)
    (path/'build').symlink_to(ROOT/'build')
    (path/'config-out').symlink_to(ROOT/'config')       # new precision profiles of tools.convert
    # tools/measure keeps its things below the home, and the tests that ask for TT-NN run if there are cards.
    env = dict(os.environ, RAPIDTT_HOME=str(args.home))
    if not any(seen.get('pretended') for seen in machine.seen):
        env.setdefault('RAPIDTT_TTNN', '1')
    # env.sh and the loader need the runtime's PWD, not a change of working directory for Python. -P keeps
    # the caller's tree from taking precedence over the copy on PYTHONPATH, even with -m or -c.
    script = 'set -eu; here=$PWD; cd "$1"; shift; source ./env.sh; runtime=$PWD; cd "$here"; PWD="$runtime" rapid_python -P "$@"'
    try:
        return subprocess.run(['bash', '-c', script, 'python', str(path), *rest], env=env).returncode
    finally:
        shutil.rmtree(path, ignore_errors=True)
        lock.close()


def version():
    """And the commit, if this tree is a checkout."""
    text = f'RapidTT {__version__}'
    if (ROOT/'.git').exists() and shutil.which('git'):
        done = subprocess.run(['git', '-C', str(ROOT), 'log', '-1', '--format=%h'], capture_output=True, text=True)
        text += f' ({done.stdout.strip()})' if done.stdout.strip() else ''
    return text


def arguments(argv):
    """(the command and its options, what is for the program behind it)"""
    import argparse
    if argv == ['--version']:
        print(version())
        raise SystemExit(0)
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument('--home', type=Path, default=os.environ.get('RAPIDTT_HOME') or Path.home()/'.local/share/rapidtt')
    common.add_argument('--machine', metavar='FILE')
    if argv[:1] in (['get'], ['python']):               # their words are not for this parser
        rest, own = argv[1:], []
        if argv[0] == 'python':
            while rest[:1] and rest[0].partition('=')[0] in ('--home', '--machine', '--hosts'):
                n = 1 if '=' in rest[0] else 2
                own, rest = own+rest[:n], rest[n:]
        else:
            kept, i = [], 0
            while i < len(rest):
                if rest[i].partition('=')[0] in ('--home', '--machine'):
                    n = 1 if '=' in rest[i] else 2
                    own, i = own+rest[i:i+n], i+n
                else:
                    kept, i = [*kept, rest[i]], i+1
            rest = kept
        common.add_argument('--hosts')
        args = common.parse_args(own)
        args.command = argv[0]
    else:
        p = argparse.ArgumentParser(prog='bin/rapidtt', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
        sub = p.add_subparsers(dest='command', required=True, metavar='setup|get|levels|serve|python')
        for name in ('setup', 'levels', 'serve'):
            s = sub.add_parser(name, parents=[common], allow_abbrev=False, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
            s.add_argument('--hosts', metavar='A,B')
            if name != 'setup':
                s.add_argument('model', metavar='MODEL[:LEVEL]' if name == 'serve' else 'MODEL')
                s.add_argument('--cards', type=int)
            if name == 'serve':
                s.add_argument('--host', default='127.0.0.1', help='addresses to listen on, comma-separated')
                s.add_argument('--port', type=int, default=8001)
        if argv[:1] and argv[0] in ('get', 'python', '-h', '--help') or not argv:
            p.print_help()
            raise SystemExit(0)
        args, rest = p.parse_known_args(argv)
        if args.command == 'setup' and rest:
            p.error(f'unknown: {" ".join(rest)}')
    args.home = Path(args.home).expanduser().resolve()
    return args, rest


def main(argv=None):
    args, rest = arguments(sys.argv[1:] if argv is None else argv)
    try:
        if args.command == 'setup':
            code = setup(args)
        else:
            code = dict(get=get, levels=levels, serve=serve, python=python)[args.command](args, rest)
    except KeyboardInterrupt:
        say('stopped')
        code = 130
    raise SystemExit(code)


if __name__ == '__main__':
    main()
