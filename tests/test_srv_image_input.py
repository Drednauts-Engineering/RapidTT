"""From the image in a request to its pixels: the steps of the release, what is refused and why, and where the server goes to
fetch one. The servers of these tests are at 127.0.0.5, which plays the internet; 127.0.0.1 stays what it is."""
import asyncio
import base64
from contextlib import contextmanager
from dataclasses import replace
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import socket
import sys
import threading
import time
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

from rapidtt import image_input, images
from rapidtt.image_input import ImageError, Ledger, expand, released, scale
from rapidtt.images import VISION, bf16
from rapidtt.formats.request import ImagePart
from tests.srv_harness import release
from tests.test_images import ANSWERS, active, digest

LEVELS = bf16((np.arange(256, dtype='f')/255-.5)/.5)        # what an encoder makes of the numbers from 0 to 255


def picture(width, height, mode='RGB', seed=0):
    noise = np.random.default_rng(seed).integers(0, 256, (height//8+1, width//8+1, 3), np.uint8)
    return Image.fromarray(noise).resize((width, height)).convert(mode)


def file(image, kind='PNG', **options):
    out = io.BytesIO()
    image.save(out, kind, **options)
    return out.getvalue()


@cache
def files():
    """Images as clients send them: of sizes that some release scales in a way of its own, and of all kinds that a file can have. DeepSeek V4.1
    is asked here what it makes of them, the other releases by tests/check_image_release.py."""
    turned, clear, frames = Image.Exif(), picture(640, 480, 'RGBA'), [picture(300, 200, 'P', seed) for seed in range(2)]
    turned[0x0112] = 6
    clear.putalpha(picture(640, 480, 'L', 1))
    return dict(
        tiny=file(picture(1, 1)), small=file(picture(3, 2)), odd=file(picture(641, 479)), large=file(picture(2500, 1700), 'JPEG'),
        exact=file(picture(546, 546)), whole_cells=file(picture(560, 840)),     # they stay as they are: for DeepSeek, for Mistral and Muse
        half=file(picture(3080, 56)),                                           # Mistral takes the mean of 2 x 2 pixels
        largest=file(picture(4700, 3700), compress_level=0),                    # too large for all
        wide=file(picture(3000, 40)), tall=file(picture(40, 3000)),
        widest=file(picture(3000, 15)), too_tall=file(picture(7, 4000)),        # Qwen takes the one and refuses the other
        gray=file(picture(640, 480, 'L'), 'JPEG'), cmyk=file(picture(640, 480, 'CMYK'), 'JPEG'), one_bit=file(picture(640, 480, '1')),
        sixteen_bits=file(Image.fromarray(np.asarray(picture(640, 480, 'L'), '<u2')*2)), webp=file(picture(700, 900), 'WEBP'),
        translucent=file(clear), translucent_gray=file(clear.convert('LA')), palette=file(frames[0], transparency=frames[0].getpixel((0, 0))),
        clear_colour=file(ImageOps.posterize(picture(640, 480), 1), transparency=(128,)*3),
        animation=file(frames[0], 'GIF', save_all=True, append_images=frames[1:], transparency=frames[0].getpixel((0, 0))),
        turned=file(picture(800, 600), 'JPEG', exif=turned), broken_exif=file(picture(300, 200), exif=b'MM\0'))


def data_url(content, kind='png'):
    return f'data:image/{kind};base64,{base64.b64encode(content).decode()}'


def load(ledger, *urls):
    return asyncio.run(ledger.load([ImagePart(f'image {i}', url) for i, url in enumerate(urls)]))


class Pixels(unittest.TestCase):
    def official(self, content, ratio=VISION.ratio):
        """load_image() of the release, up to the pixels that it gives to torch, which is not here."""
        class Pixels(Exception):
            pass

        def from_numpy(x):
            raise Pixels(x)
        torch = ModuleType('torch')
        torch.Tensor, torch.from_numpy = object, from_numpy
        spec = importlib.util.spec_from_file_location('image_processor', Path(release())/'inference/image_processor.py')
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'torch': torch, 'image_processor': module}):
            spec.loader.exec_module(module)
        args = NS(vision_patch_size=VISION.patch, vision_downsample_ratio=VISION.merge, vision_max_n_token=VISION.tokens,
                  vision_min_pixels=VISION.pixels, vision_max_wh_ratio=ratio)
        with self.assertRaises(Pixels) as caught:
            module.load_image({'data': content}, args)
        return caught.exception.args[0]

    def test_same_as_the_release(self):
        cases = files() | {p.stem: p.read_bytes() for p in (Path(release())/'inference/examples/images').iterdir()}
        for name, content in cases.items():
            with self.subTest(name):
                grid, pixels = scale(content)
                self.assertEqual((pixels.dtype, pixels.shape), (np.uint8, (*grid.size, 3)))
                np.testing.assert_array_equal(pixels, self.official(content))

    def test_same_as_the_other_releases(self):
        """In BF16, with which their encoders begin."""
        for name, known in json.loads(ANSWERS.read_text()).items():
            self.assertEqual(known['files'].keys(), files().keys())
            for what, answer in known['files'].items():
                with self.subTest(name, file=what), active(name):
                    if answer is None:
                        with self.assertRaises(ImageError):
                            scale(files()[what])
                        continue
                    grid, pixels = scale(files()[what])
                    self.assertEqual(pixels.shape, (*grid.size, 3))
                    self.assertEqual(f'{grid.rows}x{grid.columns} {digest(pixels if pixels.dtype == np.uint16 else LEVELS[pixels])}', answer)

    def test_a_model_that_presses_wide_images_together(self):
        wide, vision = file(picture(3000, 40)), replace(VISION, ratio=4)
        with patch.object(images, 'VISION', vision), patch.object(image_input, 'VISION', vision):
            np.testing.assert_array_equal(scale(wide)[1], self.official(wide, ratio=4))


class Refused(unittest.TestCase):
    def refused(self, problem, *urls, ledger=None):
        with self.assertRaisesRegex(ImageError, problem):
            load(ledger or Ledger(), *urls)

    def test_files(self):
        photo = file(picture(300, 200), 'JPEG')
        good = data_url(photo)
        for name, content, problem in (
                ('text', b'<html>no</html>', 'is not a JPEG, PNG, GIF or WebP file'),
                ('nothing', b'', 'is not a JPEG, PNG, GIF or WebP file'),
                ('another format', file(picture(9, 9), 'BMP'), 'is not a JPEG, PNG, GIF or WebP file'),
                ('half a photo', photo[:len(photo)//2], 'is broken: image file is truncated'),
                ('half a PNG', file(picture(300, 200))[:900], 'is broken: '),
                ('too many bytes', bytes(image_input.MAX_BYTES+1), 'is larger than 20 MB')):
            with self.subTest(name):
                self.refused('^image 1: the image '+problem, good, data_url(content), good)
        # A few bytes on the wire, 400 megabytes in memory: refused before it is decoded.
        for size in ((8001, 8000), (15000, 15000)):
            with patch.object(Image.Image, 'convert', side_effect=AssertionError('decoded')):
                self.refused('^image 0: the image has more than 64,000,000 pixels', data_url(file(Image.new('1', size))))

    def test_one_problem_is_enough(self):
        async def fetch(ledger, url):
            await asyncio.sleep(60)
        with patch.object(Ledger, '_fetch', fetch):
            begin = time.monotonic()
            self.refused('^image 1: the image is not a JPEG', 'http://slow.test/', data_url(b''), 'http://slow.test/')
            self.assertLess(time.monotonic()-begin, 5)

    def test_urls(self):
        for url in ('/etc/passwd', 'file:///etc/passwd', 'image.png', '', 'ftp://example.com/a.png', 'javascript:1'):
            with self.subTest(url):
                self.refused('^image 0: the image needs a data:, http: or https: URL', url)
        self.refused('data: URL without ;base64', 'data:image/svg+xml,<svg/>')
        self.refused('data: URL with broken base64', 'data:image/png;base64,abcde')
        self.refused('data: URL with broken base64', 'data:image/png;base64,あ')

    def test_requests(self):
        small = data_url(file(picture(9, 9)))
        self.assertEqual(len(load(Ledger(), *[small]*image_input.MAX_IMAGES)), 100)
        self.refused('at most 100 images, not 101', *[small]*(image_input.MAX_IMAGES+1))
        # 184 tokens each. The same image again needs no more room.
        with patch.object(image_input, 'IMAGE_STORE_TOKENS', 2*184):
            others = [data_url(file(picture(9, 9, seed=i))) for i in range(3)]
            load(Ledger(), *others[:2], others[0])
            self.refused('at most 368 tokens together, not 552', *others)


class Bases(unittest.TestCase):
    def test_an_image_keeps_its_base(self):
        ledger = Ledger()
        a, b = picture(300, 200), picture(300, 200, seed=1)
        first, second = load(ledger, data_url(file(a)), data_url(file(b)))
        self.assertEqual((first.base, second.base), (images.FIRST, images.FIRST+first.grid.tokens))
        # The same file, the same pixels in another file, and both once more after the pixels are gone from here.
        ledger.recent.clear()
        again = load(ledger, data_url(file(b)), data_url(file(a, 'WEBP', lossless=True)), data_url(file(a)), data_url(file(a)))
        self.assertEqual([i.base for i in again], [second.base, first.base, first.base, first.base])
        self.assertEqual(load(ledger, data_url(file(picture(200, 300))))[0].base, second.base+second.grid.tokens)

    def test_equal_pixels_in_another_grid_are_another_image(self):
        ledger = Ledger()
        gray = [load(ledger, data_url(file(Image.new('RGB', size, (9, 9, 9)))))[0] for size in ((560, 840), (840, 560))]
        self.assertEqual(gray[0].pixels.tobytes(), gray[1].pixels.tobytes())
        self.assertNotEqual(gray[0].base, gray[1].base)

    def test_a_known_file_is_not_decoded_again(self):
        ledger, urls = Ledger(), [data_url(file(picture(9, 9, seed=i))) for i in range(3)]
        load(ledger, *urls)
        with patch.object(image_input, 'scale', side_effect=ImageError('was decoded')):
            load(ledger, *urls)
        with patch.object(image_input, 'RECENT_BYTES', 2*546*546*3):
            load(ledger, urls[1], urls[0])
            self.assertEqual(len(ledger.recent), 2)
            with patch.object(image_input, 'scale', side_effect=ImageError('was decoded')):
                load(ledger, *urls[:2])
                with self.assertRaisesRegex(ImageError, 'was decoded'):
                    load(ledger, urls[2])                       # used longest ago

    def test_the_ids_end(self):
        ledger = Ledger()
        ledger.next = images.LIMIT-1
        self.assertLess(load(ledger, data_url(file(picture(9, 9))))[0].base+VISION.tokens, 1 << 31)
        with self.assertRaisesRegex(RuntimeError, 'restart the server'):
            load(ledger, data_url(file(picture(9, 9, seed=1))))

    def test_ids_in_a_prompt(self):
        a, b = (NS(base=images.FIRST+at, grid=NS(ids=lambda base, n=n: range(base, base+n))) for at, n in ((0, 3), (3, 2)))
        prompt, F = [0, VISION.token, 5, VISION.token, VISION.token, 6], images.FIRST
        ids = expand(prompt, [b, a, b])
        self.assertEqual(ids, [0, F+3, F+4, 5, F, F+1, F+2, F+3, F+4, 6])
        self.assertEqual(released(ids), [0, *[VISION.token]*2, 5, *[VISION.token]*5, 6])
        with self.assertRaisesRegex(ImageError, 'cannot end with an image'):
            expand([0, VISION.token], [a])


class Web(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    content = file(picture(300, 200))

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.seen.append((self.path, dict(self.headers)))
        path = self.path.partition('?')[0]
        to = {'/moved': '/image', '/inside': f'http://inside.test:{self.server.other}/image', '/loop': '/loop',
              '/file': 'file:///etc/passwd'}.get(path)
        if to:
            self.send_response(302)
            self.send_header('Location', to)
            self.send_header('Content-Length', '0')
            self.end_headers()
        elif path == '/slow':
            time.sleep(1)
        elif path in ('/no-http', '/no-end-of-headers'):
            self.wfile.write(b'hello\r\n\r\n' if path == '/no-http' else b'HTTP/1.1 200 OK\r\n'+b'X: y\r\n'*20000)
            self.close_connection = True
        elif path == '/chunks':
            self.send_response(200)
            self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            for i in range(0, len(self.content), 700):
                part = self.content[i:i+700]
                self.wfile.write(b'%x;note=1\r\n%s\r\n' % (len(part), part))
            self.wfile.write(b'0\r\n\r\n')
        elif path in ('/until-the-end', '/endless', '/endless-chunks'):
            self.send_response(200)
            if path == '/endless-chunks':
                self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            try:
                while path != '/until-the-end':
                    self.wfile.write(b'1000\r\n'*(path == '/endless-chunks')+bytes(4096)+b'\r\n'*(path == '/endless-chunks'))
            except OSError:
                return
            self.wfile.write(self.content)
            self.close_connection = True
        elif path in ('/image', '/says-it-is-huge', '/ends-early', '/a%20b%C3%A9'):
            size = {'/says-it-is-huge': 1 << 40, '/ends-early': len(self.content)+1}.get(path, len(self.content))
            self.wfile.write(b'HTTP/1.1 103 Early Hints\r\nLink: </style.css>\r\n\r\n')
            self.send_response(200)
            self.send_header('Content-Length', str(size))
            self.end_headers()
            self.wfile.write(self.content)
            self.close_connection = path == '/ends-early'
        else:
            self.send_error(404)


class Fetching(unittest.TestCase):
    NAMES = {'pictures.test': ['127.0.0.5'], 'inside.test': ['127.0.0.1'], 'both.test': ['127.0.0.5', '127.0.0.1'],
             'six.test': ['::1'], 'dead-end.test': ['127.0.0.5', '127.0.0.6']}

    @contextmanager
    def web(self, address):
        server = ThreadingHTTPServer((address, 0), Web)
        server.seen, server.daemon_threads = [], True
        thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01))
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

    def setUp(self):
        self.out, self.inside = (self.enterContext(self.web(a)) for a in ('127.0.0.5', '127.0.0.1'))
        self.out.other = self.inside.server_address[1]
        self.port = self.out.server_address[1]
        self.looked_up = []
        real, public = socket.getaddrinfo, image_input._public

        def getaddrinfo(name, port, *args, **options):
            if name not in self.NAMES:
                return real(name, port, *args, **options)
            self.looked_up.append(name)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', (address, port)) for address in self.NAMES[name]]
        self.enterContext(patch.object(socket, 'getaddrinfo', getaddrinfo))
        self.enterContext(patch.object(image_input, '_public', lambda a: a in ('127.0.0.5', '127.0.0.6') or public(a)))

    def fetch(self, path, host='pictures.test', port=None):
        return load(Ledger(), f'http://{host}:{port or self.port}{path}')[0]

    def refused(self, problem, *args, **options):
        with self.assertRaisesRegex(ImageError, '^image 0: the image '+problem):
            self.fetch(*args, **options)

    def test_every_way_to_send_a_file(self):
        want = scale(Web.content)[1]
        for path in ('/image', '/image?size=1&x=/?', '/chunks', '/until-the-end', '/moved', '/a b\u00e9'):
            with self.subTest(path):
                np.testing.assert_array_equal(self.fetch(path).pixels, want)
        path, headers = self.out.seen[1]
        self.assertEqual((path, headers['Host']), ('/image?size=1&x=/?', f'pictures.test:{self.port}'))

    def test_answers_without_an_image(self):
        self.refused('cannot be fetched: pictures.test answers 404', '/nothing')
        self.refused('cannot be fetched: more than 5 redirects', '/loop')
        self.assertEqual(sum(path == '/loop' for path, _ in self.out.seen), 6)
        for path in ('/ends-early', '/no-http', '/no-end-of-headers'):
            self.refused('cannot be fetched: ', path)
        self.refused('cannot be fetched: ', '/image', port=1)
        self.refused('cannot be fetched: ', '/image', port=99999)
        self.refused('cannot be fetched: ', '/image', host='no-such-name.invalid')

    def test_size_and_time(self):
        self.refused('is larger than 20 MB', '/says-it-is-huge')
        with patch.object(image_input, 'MAX_BYTES', 1 << 20):
            self.refused('is larger than 1 MB', '/endless')
            self.refused('is larger than 1 MB', '/endless-chunks')
        with patch.object(image_input, 'FETCH_SECONDS', 0.2):
            begin = time.monotonic()
            self.refused('could not be fetched within 0.2 s', '/slow')
            self.assertLess(time.monotonic()-begin, 0.9)

    def test_private_places(self):
        """By the address behind the name, also after a redirect, and if only one of several addresses is private."""
        for host, path in (('inside.test', '/image'), ('127.0.0.1', '/image'), ('127.1', '/image'), ('2130706433', '/image'),
                           ('localhost', '/image'), ('[::1]', '/image'), ('[::ffff:127.0.0.1]', '/image'), ('six.test', '/image'),
                           ('both.test', '/image'), ('pictures.test', '/inside')):
            with self.subTest(host+path):
                self.refused('cannot be fetched: .+ is not a public address', path, host=host, port=None if path == '/inside'
                             else self.inside.server_address[1])
        self.assertEqual(self.inside.seen, [])
        self.refused('cannot be fetched: file:///etc/passwd is not an http: or https: URL', '/file')

    def test_a_name_is_looked_up_once(self):
        """A second answer could be another address than the one that was checked."""
        self.fetch('/image')
        self.assertEqual(self.looked_up, ['pictures.test'])

    def test_the_next_address_after_one_that_does_not_answer(self):
        self.NAMES['dead-end.test'].reverse()
        self.fetch('/image', host='dead-end.test')

    def test_https_checks_the_certificate_for_the_name(self):
        asked = []

        async def open_connection(*where, **how):
            asked.append((where, how))
            raise OSError('enough')
        with patch.object(asyncio, 'open_connection', open_connection):
            ledger = Ledger()
            for url in ('https://pictures.test/a.png', 'http://pictures.test/a.png'):
                with self.assertRaisesRegex(ImageError, 'enough'):
                    load(ledger, url)
        self.assertEqual(asked, [(('127.0.0.5', 443), dict(ssl=ledger.tls, server_hostname='pictures.test')),
                                 (('127.0.0.5', 80), dict(ssl=None, server_hostname=None))])
        self.assertTrue(ledger.tls.check_hostname)


class Addresses(unittest.TestCase):
    def test_public(self):
        for address in ('127.0.0.1', '10.1.2.3', '172.16.0.1', '192.168.1.1', '169.254.169.254', '100.64.0.1', '0.0.0.0', '224.0.0.1',
                        '240.0.0.1', '255.255.255.255', '::1', '::', 'fe80::1', 'fe80::1%lo', 'fd00::1', 'ff02::1', '2001:db8::1',
                        '::ffff:127.0.0.1', '::ffff:10.0.0.1', '::ffff:169.254.169.254'):
            with self.subTest(address):
                self.assertFalse(image_input._public(address))
        for address in ('1.1.1.1', '2606:4700:4700::1111'):
            with self.subTest(address):
                self.assertTrue(image_input._public(address))

    def test_a_public_address_of_this_machine(self):
        """127.0.0.1 here: only the last check is left, and to reach itself the machine starts from the address it goes to."""
        class Anywhere(image_input.ipaddress.IPv4Address):
            is_global = True
        with patch.object(image_input.ipaddress, 'ip_address', Anywhere):
            self.assertFalse(image_input._public('127.0.0.1'))


if __name__ == '__main__':
    unittest.main()
