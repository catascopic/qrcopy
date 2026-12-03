"""Tests for qrprint.py. Run: python -m unittest"""

import argparse
import base64
import os
import random
import unittest

import numpy as np
import segno
from segno import DataOverflowError

import fountain
import qrprint


def page_args(**kw):
    args = dict(paper=qrprint.PAPERS["letter"], margin=0.25, gutter=0.5, gutter_side="left", labels="each")
    args.update(kw)
    return argparse.Namespace(**args)


def code_image(b64, n, scale=3):
    """The packed matrix render_code made, drawn as a grayscale image with a quiet zone."""
    bits = np.unpackbits(np.frombuffer(base64.b64decode(b64), np.uint8))[:n * n].reshape(n, n)
    img = np.where(np.pad(bits, qrprint.QUIET) == 1, 0, 255).astype(np.uint8)
    return np.kron(img, np.ones((scale, scale), np.uint8))


class Base45Test(unittest.TestCase):
    def test_rfc_9285_examples(self):
        self.assertEqual(qrprint.base45_encode(b"AB"), "BB8")
        self.assertEqual(qrprint.base45_encode(b"Hello!!"), "%69 VD92EX0")
        self.assertEqual(qrprint.base45_encode(b"base-45"), "UJCLQE7W581")

    def test_round_trip(self):
        for n in range(40):
            data = os.urandom(n)
            self.assertEqual(qrprint.base45_decode(qrprint.base45_encode(data)), data)

    def test_rejects_bad_text(self):
        for text in ("GGW", "a", "A"):  # 65535 + 1, lowercase, a lone character
            with self.assertRaises(ValueError):
                qrprint.base45_decode(text)


class CapacityTest(unittest.TestCase):
    def test_fills_the_code_exactly(self):
        for version in (1, 9, 10, 26, 27, 40):
            for ecc in "LMQH":
                for encoding in ("binary", "base45"):
                    cap = qrprint.frame_capacity(version, ecc, encoding)

                    def make(n):
                        data = os.urandom(n)
                        if encoding == "base45":
                            return segno.make(qrprint.base45_encode(data), mode="alphanumeric",
                                              error=ecc, version=version, boost_error=False)
                        return segno.make(data, mode="byte", error=ecc, version=version, boost_error=False)

                    make(cap)
                    with self.assertRaises(DataOverflowError):
                        make(cap + 1)


class LayoutTest(unittest.TestCase):
    def test_codes_stay_inside_the_box_and_keep_their_quiet_zone(self):
        for paper in qrprint.PAPERS.values():
            for labels in ("each", "none"):
                for gutter_side in ("left", "top"):
                    args = page_args(paper=paper, labels=labels, gutter_side=gutter_side)
                    for size, _ in qrprint.DENSITIES.values():
                        module = qrprint.parse_length(size, "mm")
                        lay = qrprint.make_layout(args, 40, module)
                        left, top, right, bottom = lay.box
                        gap_x, gap_y = qrprint.gaps(module, lay.labels)
                        eps = 1e-9
                        self.assertGreaterEqual(lay.xs[0], left - eps)
                        self.assertLessEqual(lay.xs[-1] + lay.code, right + eps)
                        self.assertGreaterEqual(lay.ys[0], top + qrprint.HEADER_H + gap_x - eps)
                        label = qrprint.QUIET * module + qrprint.LABEL_H if lay.labels else 0
                        self.assertLessEqual(lay.ys[-1] + lay.code + label, bottom + eps)
                        for a, b in zip(lay.xs, lay.xs[1:]):
                            self.assertGreaterEqual(b - a, lay.code + gap_x - eps)
                        for a, b in zip(lay.ys, lay.ys[1:]):
                            self.assertGreaterEqual(b - a, lay.code + gap_y - eps)

    def test_matches_the_planned_densities(self):
        # No gutter or labels, as in the table qrprint was designed from
        args = page_args(gutter_side="none", gutter=0.0, labels="none")
        grids = {name: qrprint.make_layout(args, 40, qrprint.parse_length(size, "mm"))
                 for name, (size, _) in qrprint.DENSITIES.items()}
        self.assertEqual({k: (v.rows, v.cols) for k, v in grids.items()},
                         {"phone": (3, 2), "easy": (5, 4), "4dot": (8, 6), "3dot": (11, 8), "2dot": (17, 13)})

    def test_grid_picks_whole_dots(self):
        args = page_args()
        n = qrprint.modules_per_side(40)
        module = qrprint.module_for_grid(8, 6, n, qrprint.content_box(args)[2], True)
        self.assertAlmostEqual(module * qrprint.DPI, round(module * qrprint.DPI))
        lay = qrprint.make_layout(args, 40, module, (8, 6))
        self.assertEqual((lay.rows, lay.cols), (8, 6))


class DetailsTest(unittest.TestCase):
    def plan(self, n_codes, paragraphs):
        return qrprint.Plan([None] * n_codes, [], [], None, paragraphs, "")

    def test_details_fit_below_the_codes_or_get_their_own_page(self):
        args = page_args(gutter=0.0, labels="none")
        for size, _ in qrprint.DENSITIES.values():
            lay = qrprint.make_layout(args, 40, qrprint.parse_length(size, "mm"))
            details = ["word " * 300] * 3
            need = qrprint.details_height(details, lay)
            fit = qrprint.codes_before_details(lay, need)
            self.assertLess(fit, lay.per_page)
            self.assertGreaterEqual(lay.box[3] - qrprint.details_top(lay, fit), need)
            per = lay.per_page
            self.assertEqual(qrprint.paginate(lay, self.plan(per + fit, details)), (2, False))
            self.assertEqual(qrprint.paginate(lay, self.plan(per + fit + 1, details)), (3, True))


class RoundTripTest(unittest.TestCase):
    def codes(self, content, encoding, spares):
        version, ecc = 10, "M"
        block_size = qrprint.frame_capacity(version, ecc, encoding) - fountain.OVERHEAD
        encoder = fountain.Encoder("data.bin", content, block_size)
        frames = [encoder.frame(s) for s in range(encoder.k + spares)]
        if encoding == "base45":
            contents = [(qrprint.base45_encode(f), "alphanumeric") for f in frames]
        else:
            contents = [(f, "byte") for f in frames]
        n = qrprint.modules_per_side(version)
        return encoder, [code_image(c, n) for c in qrprint.render_codes(contents, version, ecc)]

    def decode(self, images):
        decoder = None
        for img in images:
            for file_id, length, block_size, seq, block in qrprint.frames_in(img):
                decoder = decoder or fountain.Decoder(file_id, length, block_size)
                decoder.add(seq, block)
        return decoder

    def test_binary_and_base45(self):
        content = os.urandom(3000)
        for encoding in ("binary", "base45"):
            encoder, images = self.codes(content, encoding, 0)
            self.assertEqual(self.decode(images).result(), ("data.bin", content))

    def test_spares_replace_lost_codes(self):
        content = os.urandom(3000)
        encoder, images = self.codes(content, "binary", 12)
        rng = random.Random(1)
        lost = set(rng.sample(range(encoder.k), 4))
        decoder = self.decode(img for i, img in enumerate(images) if i not in lost)
        self.assertEqual(decoder.result(), ("data.bin", content))

    def test_many_codes_on_one_page_image(self):
        content = os.urandom(6000)
        encoder, images = self.codes(content, "binary", 0)
        h, w = images[0].shape
        cols = 4
        rows = -(-len(images) // cols)
        page = np.full((rows * h, cols * w), 255, np.uint8)
        for i, img in enumerate(images):
            r, c = divmod(i, cols)
            page[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
        self.assertEqual(self.decode([page]).result(), ("data.bin", content))


def scan_bare(data, encoding, version=10, ecc="M"):
    """Encode a bare backup, read each code the way a scanner app would, and join their text."""
    import zxingcpp

    contents = qrprint.bare_codes(data, encoding, version, ecc)
    n = qrprint.modules_per_side(version)
    texts = []
    for b64 in qrprint.render_codes(contents, version, ecc):
        (result,) = zxingcpp.read_barcodes(code_image(b64, n), formats=zxingcpp.BarcodeFormat.QRCode)
        texts.append(result.text)
    return contents, texts


class BareTest(unittest.TestCase):
    def test_text_round_trip_with_unicode(self):
        rng = random.Random(2)
        words = ["alpha", "beta", "naïve", "café", "日本語", "x", "12", "end."]
        text = "\n".join(" ".join(rng.choice(words) for _ in range(rng.randint(1, 12))) for _ in range(300))
        contents, texts = scan_bare(text.encode(), "text")
        self.assertGreater(len(contents), 3)
        self.assertEqual("".join(texts), text)
        for t in texts:
            self.assertEqual(t, t.strip())  # nothing for a scanner app to trim

    def test_splits_avoid_whitespace_and_stay_in_capacity(self):
        cap = qrprint.byte_capacity(10, "M")
        data = ("ab " * 2000 + "\n\nword").encode()
        pieces = qrprint.split_text(data, cap)
        self.assertEqual(b"".join(pieces), data)
        for p in pieces:
            self.assertLessEqual(len(p), cap)
            self.assertNotIn(p[:1], (b" ", b"\n"))
            self.assertNotIn(p[-1:], (b" ", b"\n"))

    def test_base32_and_base64(self):
        import base64 as b64

        cap32 = qrprint.data_per_code("bare", "base32", 10, "M")
        for size in (1, 4, 5, cap32, cap32 + 3, 3 * cap32 - 1, 3 * cap32):
            data = os.urandom(size)
            contents, texts = scan_bare(data, "base32")
            self.assertEqual(b64.b32decode("".join(texts)), data, size)
            # Only the last code may need byte mode, for its "=" padding
            self.assertTrue(all(mode == "alphanumeric" for _, mode in contents[:-1]))
            contents, texts = scan_bare(data, "base64")
            self.assertEqual(b64.b64decode("".join(texts)), data, size)

    def test_text_check(self):
        good = ["hello world\n", "one\ntwo\n\nthree", "café ünïcode"]
        for text in good:
            self.assertIsNone(qrprint.text_problem(text.encode()), text)
        bad = {
            b"\xff\xfe": "UTF-8", b"": "empty", "﻿hi".encode(): "byte order mark",
            b"a\r\nb": "carriage return", b"a\tb": "tab", b" lead": "starts", b"trail \n": "ends",
            b"x\n\n": "ends", b"line \nnext": "end of line 1", "café".encode(): "NFC",
            "a b".encode(): "NO-BREAK SPACE", b"a\x00b": "U+0000",
        }
        for data, reason in bad.items():
            self.assertIn(reason, qrprint.text_problem(data) or "", data)


class PayloadTest(unittest.TestCase):
    def test_zip_kept_and_file_wrapped(self):
        import tempfile
        import zipfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp, "notes.txt")
            plain.write_text("hello " * 1000)
            name, data, wrapped = qrprint.prepare_payload(plain, "deflate")
            self.assertEqual((name, wrapped), ("notes.txt.zip", True))
            self.assertLess(len(data), 1000)
            with zipfile.ZipFile(__import__("io").BytesIO(data)) as z:
                self.assertEqual(z.read("notes.txt"), plain.read_bytes())

            archive = Path(tmp, "a.zip")
            archive.write_bytes(data)
            self.assertEqual(qrprint.prepare_payload(archive, "deflate"), ("a.zip", data, False))

            noise = Path(tmp, "noise.bin")
            noise.write_bytes(os.urandom(5000))
            _, data, _ = qrprint.prepare_payload(noise, "best")
            self.assertLess(len(data), 5000 + 200)  # stored, not inflated by compression


if __name__ == "__main__":
    unittest.main()
