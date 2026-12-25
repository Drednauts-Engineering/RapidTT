"""Looks at the cores of a card from outside while programs run there: with tt-exalens, in a process of its own beside the test.

Cards have hung when tools did this carelessly. What this file does about it:
  The test asks for cores in the coordinates of TT-Metal, and here they become places on the chip. Only tiles are touched that are there and of
  the right kind, and a core has to answer with its own place first. (The doors of the GDDR do not know theirs.)
  It only reads, but for one register of a core: the selection of its debug bus. It never stops a core.
  It never sets the counters of the NoC interfaces back, for the barriers of TT-Metal compare them with their own. Only differences count.
  What it reads of an L1 lies inside of it, at most 64 bytes at a time.
"""
import bisect
from collections import Counter
import glob
import json
import os
import re
import subprocess
import sys
import time

DEBUG = 0xffb12000                                          # the debug registers of a core
SELECT, SHOWN = DEBUG+0x54, DEBUG+0x5c                      # of its debug bus: which word, and the word
# The counters of the NoC interface of a core, which asks others (MST) and whose L1 they read (SLV), and of a door of the GDDR or of an Ethernet link.
# Data are counted in words of 64 bytes. Where they are differs between the kinds of tiles: tt-exalens knows it. The door to the host does not count what
# the cores read of its RAM.
CORE = [f'NIU_MST_{c}' for c in ('RD_DATA_WORD_RECEIVED', 'RD_REQ_SENT', 'NONPOSTED_WR_DATA_WORD_SENT', 'POSTED_WR_DATA_WORD_SENT')]+['NIU_SLV_RD_DATA_WORD_SENT']
DOOR = [f'NIU_SLV_{c}' for c in ('RD_DATA_WORD_SENT', 'RD_REQ_RECEIVED', 'NONPOSTED_WR_DATA_WORD_RECEIVED', 'POSTED_WR_DATA_WORD_RECEIVED')]
L1 = 1536 << 10
RISCS = 'ncrisc', 'brisc', 'trisc0', 'trisc1', 'trisc2'
# Where the firmware of a processor is in L1 (tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h of TT-Metal 0.84.0). It is there when it has no kernel to run.
FIRMWARE = dict(brisc=range(15360, 24576), ncrisc=range(24576, 27136), trisc0=range(27136, 29696), trisc1=range(29696, 32256), trisc2=range(32256, 34816))
WRAPPERS = 'brisck.cc', 'ncrisck.cc', 'trisck.cc', 'chlkc_list.h'              # of TT-Metal, around the main function of a kernel
START = 'firmware_common.h'         # there a kernel that has been loaded waits until its program starts
NAMELESS = re.compile(r'tag \(\d+\) at offset \d+::')     # how tt-exalens calls a namespace or a lambda without a name


def select(rd, daisy, sig):
    return 1 << 29 | rd << 25 | daisy << 16 | sig


# Words of the debug bus (ttexalens/hardware/blackhole/functional_worker_debug_bus_signals.py).
PC = dict(brisc=select(1, 7, 11), trisc0=select(1, 7, 13), trisc1=select(1, 7, 15), trisc2=select(1, 7, 17), ncrisc=select(1, 7, 25))
STATE = select(3, 3, 1), select(2, 1, 12), select(0, 1, 12), select(0, 3, 4)
BITS = dict(math=(0, 1 << 25), a=(0, 1 << 22), b=(0, 1 << 23), a_room=(0, 1 << 20), b_room=(0, 1 << 21), unpack_empty=(1, 1 << 9), unpacking=(2, 0x30))


# ---- in the process of the probe ---------------------------------------------------------------------------------------------------
class Tile:
    def __init__(self, place, counters):
        from ttexalens.context import NocId
        self.read32, self.write32, self.at, self.block = place.noc_read32, place.noc_write32, tuple(place.to('noc0')), place
        stores = [place.noc_block.get_register_store(noc) for noc in (NocId.NOC0, NocId.NOC1)]
        self.counters = [[store.get_register_noc_address(name) for name in counters] for store in stores]
        self.name = stores[0].get_register_noc_address('NOC_NODE_ID')

    def check(self):
        shown = self.read(self.name)
        if (shown & 63, shown >> 6 & 63) != self.at:
            raise RuntimeError(f'the core at {self.at} says that it is at {shown & 63, shown >> 6 & 63}')
        return self

    def read(self, address):
        return self.read32(address, safe_mode=False)

    def word(self, selection):
        self.write32(SELECT, selection, safe_mode=False)
        return self.read(SHOWN)

    def pc(self, risc):
        pc = self.word(PC[risc]) & 0x3fffffff
        return pc | 1 << 31 if risc == 'ncrisc' and pc >> 28 == 7 else pc

    def l1(self, address, size=64):
        if not (0 <= address and address+size <= L1 and size <= 64):
            raise ValueError(f'{address:#x} is not in L1')
        buffer = bytearray(size)
        self.block.noc_read(address, buffer, safe_mode=False)
        return bytes(buffer)

    def counts(self):
        return [[self.read(address) for address in noc] for noc in self.counters]


class Probe:
    def open(self, cards):
        """cards: {unique id of a chip: [[x, y] of its cores in the coordinates of TT-Metal]}. Only the chips of this host are opened."""
        import tt_umd
        found = tt_umd.TopologyDiscovery

        class Local:
            @staticmethod
            def _here(options):
                options = options or tt_umd.TopologyDiscoveryOptions()
                options.discover_remote_devices = options.wait_on_ethernet_link_training = False
                return options
            discover = staticmethod(lambda options=None, *a, **k: found.discover(Local._here(options), *a, **k))
            create_cluster_descriptor = staticmethod(lambda options=None, *a, **k: found.create_cluster_descriptor(Local._here(options), *a, **k))
        tt_umd.TopologyDiscovery = Local
        from ttexalens.context import NocId
        from ttexalens.coordinate import OnChipCoordinate
        from ttexalens.tt_exalens_init import init_ttexalens
        self.context = init_ttexalens(noc_id=NocId.NOC1)
        chips = {int(d.unique_id): d for d in self.context.devices.values()}
        self.cores, self.doors, self.banks, places = {}, {}, {}, {}
        for uid, cores in cards.items():
            chip = chips[int(uid)]
            there = {tuple(p.to('noc0')) for p in chip.get_block_locations('functional_workers')}
            tiles = []
            for x, y in cores:
                place = OnChipCoordinate(x, y, 'translated', chip, 'tensix')
                if tuple(place.to('noc0')) not in there:
                    raise RuntimeError(f'{x},{y} is no core of chip {uid}')
                tiles.append(Tile(place, CORE).check())
            self.cores[uid] = tiles
            self.doors[uid] = {kind: [Tile(p, DOOR) for p in chip.get_block_locations(kind)] for kind in ('dram', 'eth')}
            # A bank has three doors, each a tile. The logical place of one is (bank, door).
            self.banks[uid] = [t.block.to('logical')[0][0] for t in self.doors[uid]['dram']]
            places[uid] = [t.at for t in tiles]
        return places

    def census(self, uid):
        """The counters of the NoC interfaces: of the cores [cores, NoC, CORE], of the doors of the GDDR and of the links [doors, NoC, DOOR], and the
        banks of the former."""
        return dict(cores=[t.counts() for t in self.cores[uid]], banks=self.banks[uid], **{k: [t.counts() for t in d] for k, d in self.doors[uid].items()})

    def pcs(self, uid, cores, seconds):
        """Where the processors of these cores are, asked again and again: {'core risc': {address: times}}."""
        tiles = [(f'{i} {risc}', self.cores[uid][i], risc) for i in cores for risc in RISCS]
        found, end = {name: Counter() for name, _, _ in tiles}, time.monotonic()+seconds
        while time.monotonic() < end:
            for name, tile, risc in tiles:
                found[name][tile.pc(risc)] += 1
        return found

    def state(self, uid, core, seconds):
        """What the math of a core waits for: [[bits of BITS, phase of the fidelity, times]...]."""
        tile, found, end = self.cores[uid][core], Counter(), time.monotonic()+seconds
        while time.monotonic() < end:
            words = [tile.word(s) for s in STATE]
            found[tuple(int(bool(words[w] & mask)) for w, mask in BITS.values())+(words[3] >> 1 & 3,)] += 1
        return [[list(s), n] for s, n in found.most_common()]

    def lines(self, uid, core, risc, pcs, kernels):
        """The lines of C++ of addresses, while the program is still in L1: how often it was in the firmware, in the code of other programs, in the
        kernel, and the most frequent [[function, 'file:line' of the kernel, times]...] of the last. kernels: the names of its sources."""
        root = os.environ['TT_METAL_CACHE']
        paths = [p for k in kernels for p in glob.glob(f'{root}/*/kernels/{glob.escape(k)}/*/{risc}/{risc}.elf')]
        key = risc, tuple(sorted(paths))
        if key not in self.sources:
            self.sources[key] = Sources(self.context, sorted(paths))
        source, tile, found, firmware, other = self.sources[key], self.cores[uid][core], Counter(), 0, 0
        for pc, n in pcs.items():
            line = source.line(tile, int(pc)) if int(pc) not in FIRMWARE[risc] else ('', START)
            if line is None:
                other += n
            elif line[1].startswith(START):
                firmware += n
            else:
                found[line] += n
        return dict(firmware=firmware, other=other, kernel=found.total(), lines=[[*line, n] for line, n in found.most_common(16)])

    sources = {}


class Sources:
    """Finds the code around an address among the binaries of some kernels. TT-Metal runs them where they are, so that the bytes in L1 are those of
    <kernel>.elf.xip.elf. The lines are in <kernel>.elf, whose addresses can have been shifted."""
    def __init__(self, context, paths):
        self.context, self.parts, self.starts, self.where, self.shift, self.parsed, at = context, [], [], [], {}, {}, 0
        for path in paths:
            plain, code = sections(path), sections(path+'.xip.elf') if os.path.exists(path+'.xip.elf') else None
            code = code or plain
            self.shift[path] = plain['.text'][0]-code['.text'][0] if '.text' in plain and '.text' in code else 0
            for address, data, runs in code.values():
                if runs:
                    self.starts.append(at)
                    self.where.append((path, address, len(data)))
                    self.parts.append(data+bytes(64))
                    at += len(data)+64
        self.all = b''.join(self.parts)

    def _find(self, chunk):
        at = self.all.find(chunk)
        while at >= 0:
            i = bisect.bisect_right(self.starts, at)-1
            path, address, size = self.where[i]
            if at-self.starts[i]+len(chunk) <= size:
                yield path, address+at-self.starts[i]
            at = self.all.find(chunk, at+1)

    def line(self, tile, pc):
        """(function, 'file:line'), or None if it is the code of another program."""
        if not 0 <= pc < L1:
            return 'unknown', f'{pc:#x}'
        base = min(max((pc & ~3)-32, 0), L1-64)
        window, votes = tile.l1(base), Counter()
        for i in range(0, 64, 16):
            if any(window[i:i+16]):
                votes.update({(path, base+i-address) for path, address in self._find(window[i:i+16])})
        if not votes or votes.most_common(1)[0][1] < 2:
            return None
        most = max(votes.values())
        path, delta = min(k for k, v in votes.items() if v == most)             # kernels can have the same code, and then the same lines
        return self._line(path, pc, delta-self.shift[path])

    def _line(self, path, pc, delta):
        """The function where it is, and the line of the kernel that this is a part of, for the compiler puts most functions in place."""
        from ttexalens.tt_exalens_lib import parse_elf, top_callstack
        if path not in self.parsed:
            self.parsed[path] = parse_elf(path, self.context)
        elf = self.parsed[path]
        frames = top_callstack(pc, [elf], [int(elf.code_load_address)+delta], self.context, extract_variables=False)
        at = [(f.function_name, os.path.basename(f.file_info.file), f.file_info.line) for f in frames if getattr(f, 'file_info', None) and f.file_info.file]
        at = [x for x in at if x[1] not in WRAPPERS] or at
        return (NAMELESS.sub('', str(at[0][0])), f'{at[-1][1]}:{at[-1][2]}') if at else ('unknown', os.path.basename(path))


def sections(path):
    """{name: (address, bytes, whether it is code)} of an ELF32 file."""
    import struct
    data = open(path, 'rb').read()
    start, = struct.unpack_from('<I', data, 32)
    size, count, names = struct.unpack_from('<HHH', data, 46)
    heads = [struct.unpack_from('<10I', data, start+i*size) for i in range(count)]
    text = heads[names][4]
    return {data[text+h[0]:data.index(b'\0', text+h[0])].decode(): (h[3], data[h[4]:h[4]+h[5]], bool(h[1] == 1 and h[2] & 4)) for h in heads if h[1] != 8}


def main():
    """Requests come as lines of JSON, [name, arguments], and the answers go back in the same way. What the libraries print goes to the log."""
    answers, sys.stdout = sys.stdout, sys.stderr
    probe = Probe()
    for line in sys.stdin:
        name, arguments = json.loads(line)
        try:
            answer = dict(answer=getattr(probe, name)(**arguments))
        except Exception as exc:
            import traceback
            answer = dict(error=repr(exc), trace=traceback.format_exc())
        answers.write(json.dumps(answer)+'\n')
        answers.flush()


# ---- in the process of the test ----------------------------------------------------------------------------------------------------
class Client:
    """The probe of the cards of this host. A core has the number of nn/launch.py."""
    def __init__(self, cards):
        tt, mesh = cards.tt, cards.mesh
        self.uids = [str(u) for u, _ in chips(cards)]
        cores = [mesh.worker_core_from_logical_core(tt.CoreCoord(x, y)) for y in range(cards.grid.y) for x in range(cards.grid.x)]
        # It gets no file of this process, above all not the lock with which the job holds the cards.
        with open(os.path.join(os.environ['RAPIDTT_TTTOOLS_OUT'], 'probe.log'), 'ab') as log:
            self.process = subprocess.Popen([*os.environ['RAPIDTT_TOOL_LOADER'].split(), os.environ['RAPIDTT_TOOL_PYTHON'], '-B', '-c',
                                             'from tools.measure.probe import main; main()'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                            env=dict(os.environ, RAPIDTT_MEASURE='probe'))
        self.places = self.ask('open', cards={uid: [[c.x, c.y] for c in cores] for uid in self.uids})

    def ask(self, name, **arguments):
        self.process.stdin.write((json.dumps([name, arguments])+'\n').encode())
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        answer = json.loads(line) if line else dict(error='it has ended, see probe.log')
        if 'error' in answer:
            raise RuntimeError(f'the probe: {answer["error"]}\n{answer.get("trace", "")}')
        return answer['answer']

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def chips(cards):
    """[(unique id, PCI address)] of the chips of this host, in the order of the cards. TT-Metal and tt-exalens have the same ids."""
    from rapidtt import weight_dma
    tt, found = cards.tt, weight_dma.chips(cards.tt)
    return [found[cards.mesh.get_device_id(tt.MeshCoordinate(*divmod(cards.first+i, cards.shape[1])))] for i in range(cards.per_host)]
