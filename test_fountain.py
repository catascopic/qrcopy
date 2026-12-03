"""Tests for the fountain code and the QR path around it. Run: python -m unittest"""

import os
import random
import tempfile
import unittest
from pathlib import Path

import cv2
import zxingcpp

import fountain
import qrcopy
import qrsend


def transfer(content, block_size, loss, seed=0, name="file.bin"):
    """Send frames through a lossy channel until decoded; return (decoder, frames received)."""
    encoder = fountain.Encoder(name, content, block_size)
    decoder = fountain.Decoder(encoder.file_id, encoder.length, encoder.block_size)
    rng = random.Random(seed)
    seq = received = 0
    while not decoder.done:
        frame = encoder.frame(seq)
        seq += 1
        if rng.random() < loss:
            continue
        received += 1
        file_id, length, block_size, s, block = fountain.parse_frame(frame)
        decoder.add(s, block)
    return decoder, received


class FountainTest(unittest.TestCase):
    def test_clean_pass_needs_exactly_k_frames(self):
        content = os.urandom(10_000)
        decoder, received = transfer(content, 300, loss=0)
        self.assertEqual(received, decoder.k)
        self.assertEqual(decoder.result(), ("file.bin", content))

    def test_lossy_channel(self):
        for seed, loss in enumerate([0.1, 0.5, 0.9]):
            content = os.urandom(40_000)
            decoder, received = transfer(content, 400, loss, seed)
            self.assertEqual(decoder.result()[1], content)
            self.assertLessEqual(received, decoder.k + 15)

    def test_frames_in_any_order(self):
        content = os.urandom(5_000)
        encoder = fountain.Encoder("x", content, 200)
        frames = [encoder.frame(s) for s in range(encoder.k * 3)]
        random.Random(1).shuffle(frames)
        decoder = fountain.Decoder(encoder.file_id, encoder.length, encoder.block_size)
        for frame in frames:
            decoder.add(*fountain.parse_frame(frame)[3:])
        self.assertTrue(decoder.done)
        self.assertEqual(decoder.result()[1], content)

    def test_tiny_and_empty_files(self):
        for content in (b"", b"x", bytes(599), bytes(600)):
            decoder, _ = transfer(content, 600, loss=0.3)
            self.assertEqual(decoder.result()[1], content)

    def test_name_is_sent_without_directories(self):
        decoder, _ = transfer(b"hi", 100, 0, name="C:/secret/dir/notes é.txt")
        self.assertEqual(decoder.result()[0], "notes é.txt")

    def test_corrupt_frame_is_rejected(self):
        frame = bytearray(fountain.Encoder("x", b"hello", 100).frame(0))
        frame[30] ^= 1
        with self.assertRaises(fountain.FrameError):
            fountain.parse_frame(bytes(frame))

    def test_duplicate_frames_add_nothing(self):
        encoder = fountain.Encoder("x", os.urandom(1_000), 100)
        decoder = fountain.Decoder(encoder.file_id, encoder.length, encoder.block_size)
        block = fountain.parse_frame(encoder.frame(3))[4]
        self.assertTrue(decoder.add(3, block))
        self.assertFalse(decoder.add(3, block))
        self.assertEqual(decoder.rank, 1)


class QrPathTest(unittest.TestCase):
    def test_rendered_frames_read_back_byte_for_byte(self):
        """Render as the sender shows it, blur and shrink like a camera, decode as the receiver does."""
        encoder = fountain.Encoder("photo.jpg", os.urandom(3_000), 600)
        for seq in (0, encoder.k + 5):
            frame = encoder.frame(seq)
            code, version = qrsend.render(frame, "M")
            image = qrsend.compose(code, 1000, 1040, "status")
            image = cv2.GaussianBlur(cv2.resize(image, (600, 624), interpolation=cv2.INTER_AREA), (3, 3), 0)
            results = zxingcpp.read_barcodes(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
                                             formats=zxingcpp.BarcodeFormat.QRCode)
            self.assertEqual(len(results), 1, f"QR version {version} did not read")
            self.assertEqual(results[0].bytes, frame)


class SaveTest(unittest.TestCase):
    def test_safe_name(self):
        self.assertEqual(qrcopy.safe_name("../../evil.txt"), "evil.txt")
        self.assertEqual(qrcopy.safe_name("..\\..\\evil.txt"), "evil.txt")
        self.assertEqual(qrcopy.safe_name('a<b>:c?.txt'), "a_b__c_.txt")
        self.assertEqual(qrcopy.safe_name("CON.txt"), "_CON.txt")
        self.assertEqual(qrcopy.safe_name(".."), "received.bin")

    def test_save_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            first = qrcopy.save_received(out, "a.txt", b"1")
            second = qrcopy.save_received(out, "a.txt", b"2")
            self.assertEqual((first.name, second.name), ("a.txt", "a (2).txt"))
            self.assertEqual(first.read_bytes(), b"1")


if __name__ == "__main__":
    unittest.main()
