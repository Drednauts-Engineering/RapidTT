"""The images of a request: fetched, checked, and scaled to the pixels that the release makes of them.

A client gives an image as a URL: data: with the file in base64, http: or https:. Ledger.load() makes an Image of it: its
grid, its pixels, and its base, the first of the IDs that stand for it in a prompt (images.py). expand() puts these IDs into
the prompt. An ImageError says what is wrong with an image, and with which one; the server answers 400.

The server fetches http(s) URLs for everybody who may send it requests, so it must not be a way into the network around it. It
looks a name up once, refuses it unless all of its addresses are public, and connects to one of just these addresses. The same
holds for every redirect. Paths of files are refused.

Decoding and scaling a large photo takes up to a second. That is work for threads of its own: neither for the event loop,
which writes the answers to other requests, nor for the default threads of the loop, which write to the engine.
"""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
import hashlib
import http.client
import io
import ipaddress
import socket
import ssl
from urllib.parse import quote, urljoin, urlsplit

import numpy as np
from PIL import Image as Pillow, ImageOps, UnidentifiedImageError

from . import images, resample
from .images import VISION, Grid, bf16
from .worker_proto import IMAGE_STORE_TOKENS

MAX_IMAGES = 100                            # of a request
MAX_BYTES = 20 << 20                        # of a file
MAX_PIXELS = 64_000_000                     # of a file, 8,000 x 8,000: decoded, a pixel has 4 bytes
FORMATS = ('JPEG', 'PNG', 'GIF', 'WEBP')    # an animation is its first picture
FETCH_SECONDS = 10                          # for an image, with the lookup of the name and all redirects
FETCHES = 8                                 # at a time
REDIRECTS = 5
RECENT_BYTES = 256 << 20                    # of the pixels that stay here


class ImageError(Exception):
    pass


@dataclass(frozen=True, eq=False)
class Image:
    base: int
    grid: Grid
    pixels: np.ndarray                      # [height, width, 3] of grid.size and images.pixel_type()


def expand(ids, loaded):
    """A prompt with the IDs of its images, each in the place of a VISION.token."""
    out, at = [], 0
    for image in loaded:
        end = ids.index(VISION.token, at)
        out += ids[at:end]
        out += image.grid.ids(image.base)
        at = end+1
    if at == len(ids):                      # the engine computes images in chunks and the last position in a step of its own
        raise ImageError('a prompt cannot end with an image')
    return out+ids[at:]


def released(ids):
    """A prompt as the release writes it: the same token at every position of an image."""
    return [VISION.token if i >= images.FIRST else i for i in ids]


# ---- a file ------------------------------------------------------------------------------------------------------------

def scale(file):
    """The grid and the pixels of a file, in the steps of the release (Vision.scaling)."""
    colours, resize = STEPS[VISION.scaling]
    try:
        with Pillow.open(io.BytesIO(file), formats=FORMATS) as source:
            if source.width*source.height > MAX_PIXELS:
                raise Pillow.DecompressionBombError
            image = colours(source)
    except UnidentifiedImageError:
        raise ImageError('is not a JPEG, PNG, GIF or WebP file') from None
    except Pillow.DecompressionBombError:   # also what Pillow itself refuses to open
        raise ImageError(f'has more than {MAX_PIXELS:,} pixels') from None
    except Exception as exc:                # noqa: BLE001 - a decoder raises anything for a broken file
        raise ImageError(f'is broken: {exc}') from None
    try:
        grid = images.plan(*image.size)
    except ValueError as exc:
        raise ImageError(str(exc)) from None
    return grid, resize(image, *grid.size)


def _without_alpha(image):
    return image.convert('RGB')


def _over_white(image):
    """What vLLM, which these releases recommend, does before their own code: the photo is turned as its EXIF data say, and what is
    transparent becomes white."""
    with suppress(Exception):               # data that cannot be read turn nothing
        image = ImageOps.exif_transpose(image)
    if 'A' in image.getbands() or image.info.get('transparency') is not None:
        image = image.convert('RGBA')
        image = Pillow.alpha_composite(Pillow.new('RGBA', image.size, (255,)*4), image)
    return image.convert('RGB')


def _deepseek(image, height, width):
    """load_image() of the release."""
    if VISION.ratio is not None and image.width >= VISION.ratio*image.height:
        image = image.resize((width, height))
    else:
        image = ImageOps.pad(image, (width, height), color=(127, 127, 127))
    return np.asarray(image)


def _mistral(image, height, width):
    """transform_image() of mistral_common, and BF16, which the encoder of the release gets."""
    x = resample.opencv(np.asarray(image), height, width)
    x /= np.float32(255)
    x -= np.float32((0.48145466, 0.4578275, 0.40821073))
    x /= np.float32((0.26862954, 0.26130258, 0.27577711))
    return bf16(x)


STEPS = dict(deepseek=(_without_alpha, _deepseek), mistral=(_over_white, _mistral),
             qwen=(_over_white, lambda image, *size: resample.torchvision(np.asarray(image), *size, 'bicubic')),
             muse=(_over_white, lambda image, *size: resample.torchvision(np.asarray(image), *size, 'lanczos')))


def _content(grid, pixels):
    """Equal for equal images only, whatever files they came from."""
    digest = hashlib.sha256(np.array([grid.rows, grid.columns]))
    digest.update(pixels)
    return digest.digest()


def _scaled(file):
    grid, pixels = scale(file)
    return grid, pixels, _content(grid, pixels)


def _embedded(url):
    head, _, text = url.partition(',')
    if not head.lower().endswith(';base64'):
        raise ImageError('has a data: URL without ;base64')
    try:
        return base64.b64decode(text)
    except ValueError as exc:
        raise ImageError(f'has a data: URL with broken base64: {exc}') from None


def _digest(file):
    _limit(len(file))
    return hashlib.sha256(file).digest()


def _limit(size):
    if size > MAX_BYTES:
        raise ImageError(f'is larger than {MAX_BYTES >> 20} MB')


# ---- a file behind a URL -----------------------------------------------------------------------------------------------

def _public(address):
    """Whether an address is out in the internet: not private, not of this link, and not of this machine."""
    ip = ipaddress.ip_address(address)
    if not ip.is_global or ip.is_multicast:
        return False
    with socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((str(ip), 9))         # sends nothing. To reach itself, a machine starts from the same address
        except OSError:
            return True                     # no way there, as the connection will find out
        return s.getsockname()[0] != str(ip)


def _lookup(name, port):
    """The addresses of a host, IPv4 first: a host without a way to IPv6 looks them up all the same."""
    found = list(dict.fromkeys(entry[4][0] for entry in socket.getaddrinfo(name, port, type=socket.SOCK_STREAM)))
    if not all(map(_public, found)):
        raise ImageError(f'cannot be fetched: {name} is not a public address')
    return sorted(found, key=lambda address: ':' in address)


async def _body(reader, headers):
    if headers.get('transfer-encoding', '').lower() == 'chunked':
        data = bytearray()
        while size := int((await reader.readline()).partition(b';')[0], 16):
            _limit(len(data)+size)
            data += await reader.readexactly(size)
            await reader.readexactly(2)
        return bytes(data)
    if (size := headers.get('content-length')) is not None:
        _limit(int(size))
        return await reader.readexactly(int(size))
    data = bytearray()
    while part := await reader.read(1 << 16):
        data += part
        _limit(len(data))
    return bytes(data)


# ---- all images of a server --------------------------------------------------------------------------------------------

class Ledger:
    """Gives every image a base, and the same one whenever it comes again. Bases only grow while the server runs."""

    def __init__(self):
        self.next = images.FIRST
        self.bases = {}                     # digest of grid and pixels -> base
        self.recent = OrderedDict()         # digest of a file -> _scaled(file): every turn of a conversation brings its images again
        self.workers = ThreadPoolExecutor(4, 'image')
        self.lookups = ThreadPoolExecutor(FETCHES, 'lookup')        # a dead name server holds up nothing else
        self.fetches = asyncio.Semaphore(FETCHES)
        self.tls = ssl.create_default_context()

    async def load(self, parts):
        """The Images of the ImageParts of a prompt."""
        if len(parts) > MAX_IMAGES:
            raise ImageError(f'a request can have at most {MAX_IMAGES} images, not {len(parts)}')
        try:
            async with asyncio.TaskGroup() as group:            # the first problem ends the others
                tasks = [group.create_task(self._read(part)) for part in parts]
        except ExceptionGroup as problems:
            raise problems.exceptions[0] from None
        loaded = tuple(Image(self._base(content, grid), grid, pixels) for grid, pixels, content in (t.result() for t in tasks))
        tokens = sum({image.base: image.grid.tokens for image in loaded}.values())
        if tokens > IMAGE_STORE_TOKENS:
            raise ImageError(f'the images of a request can have at most {IMAGE_STORE_TOKENS:,} tokens together, not {tokens:,}: '
                             'send fewer or smaller ones')
        return loaded

    async def _read(self, part):
        run = partial(asyncio.get_running_loop().run_in_executor, self.workers)
        scheme = part.url[:6].partition(':')[0].lower()
        try:
            if scheme == 'data':
                file = await run(_embedded, part.url)
            elif scheme in ('http', 'https'):
                file = await self._fetch(part.url)
            else:
                raise ImageError('needs a data:, http: or https: URL')
            key = await run(_digest, file)
            scaled = self.recent.get(key) or await run(_scaled, file)
        except ImageError as exc:
            raise ImageError(f'{part.where}: the image {exc}') from None
        self.recent[key] = scaled
        self.recent.move_to_end(key)
        while sum(pixels.nbytes for _, pixels, _ in self.recent.values()) > RECENT_BYTES:
            self.recent.popitem(last=False)
        return scaled

    def _base(self, content, grid):
        base = self.bases.get(content)
        if base is None:
            if self.next >= images.LIMIT:
                raise RuntimeError('no IDs are left for new images: restart the server')
            base = self.bases[content] = self.next
            self.next += grid.tokens
        return base

    async def _fetch(self, url):
        try:
            async with self.fetches, asyncio.timeout(FETCH_SECONDS):
                for _ in range(REDIRECTS+1):
                    file, url = await self._get(url)
                    if file is not None:
                        return file
            raise ImageError(f'cannot be fetched: more than {REDIRECTS} redirects')
        except TimeoutError:
            raise ImageError(f'could not be fetched within {FETCH_SECONDS} s') from None
        except (OSError, EOFError, ValueError, asyncio.LimitOverrunError, http.client.HTTPException) as exc:
            raise ImageError(f'cannot be fetched: {exc}') from None

    async def _get(self, url):
        """(the file, None), or (None, the URL to which this one redirects)."""
        at = urlsplit(url)
        if at.scheme not in ('http', 'https') or not at.hostname:
            raise ImageError(f'cannot be fetched: {url[:200]} is not an http: or https: URL')
        name, tls = at.hostname.encode('idna').decode('ascii'), at.scheme == 'https'
        host = (f'[{name}]' if ':' in name else name) + (f':{at.port}' if at.port else '')
        target = quote((at.path or '/') + ('?'+at.query if at.query else ''), safe="/?%:=&~+!$,;'()*@[]")
        reader, writer = await self._connect(name, at.port or (443 if tls else 80), tls)
        try:
            writer.write(f'GET {target} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: rapidtt\r\nConnection: close\r\n'
                         'Accept: image/jpeg, image/png, image/gif, image/webp\r\n\r\n'.encode('ascii'))
            status = 100
            while status < 200:
                line, _, rest = (await reader.readuntil(b'\r\n\r\n')).partition(b'\r\n')
                status = int(line[9:12])        # HTTP/1.1 200 OK
            headers = http.client.parse_headers(io.BytesIO(rest))
            if status in (301, 302, 303, 307, 308) and headers['location']:
                return None, urljoin(url, headers['location'])
            if status != 200:
                raise ImageError(f'cannot be fetched: {at.hostname} answers {status}')
            return await _body(reader, headers), None
        finally:
            writer.transport.abort()

    async def _connect(self, name, port, tls):
        problem = None
        for address in await asyncio.get_running_loop().run_in_executor(self.lookups, _lookup, name, port):
            try:
                return await asyncio.open_connection(address, port, ssl=self.tls if tls else None,
                                                     server_hostname=name if tls else None)
            except OSError as exc:
                problem = exc
        raise problem
