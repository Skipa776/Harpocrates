#!/usr/bin/env python3
"""Build lightweight scripted diagram GIFs and PNG fallbacks, offline/stdlib only.

These are authored explanatory figures, never represented as terminal recordings.
The font and four-color raster are authored here; no external assets are loaded.
"""
import json
import re
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 800, 250
COLORS = bytes([244, 240, 231, 34, 34, 32, 96, 100, 96, 178, 76, 43])
FONT = dict((line[0], line[2:]) for line in '''A:0e11111f111111
B:1e11111e11111e
C:0e11101010110e
D:1e11111111111e
E:1f10101e10101f
F:1f10101e101010
G:0e11101711110f
H:1111111f111111
I:0e04040404040e
J:0702020212120c
K:11121418141211
L:1010101010101f
M:111b1515111111
N:11191513111111
O:0e11111111110e
P:1e11111e101010
Q:0e11111115120d
R:1e11111e141211
S:0f10100e01011e
T:1f040404040404
U:1111111111110e
V:11111111110a04
W:11111115151b11
X:11110a040a1111
Y:11110a04040404
Z:1f01020408101f
0:0e11131519110e
1:040c040404040e
2:0e11010204081f
3:1e01010601011e
4:02060a121f0202
5:1f10101e01011e
6:0e10101e11110e
7:1f010204080808
8:0e11110e11110e
9:0e11110f01010e
.:00000000000c0c
::000c0c000c0c00
-:0000001f000000
/:01010204081010'''.splitlines())


def text(pixels, message, x, y, scale=3, color=1):
    for char in message.upper():
        rows = FONT.get(char, '00' * 7)
        for row in range(7):
            bits = int(rows[row * 2:row * 2 + 2], 16)
            for col in range(5):
                if bits & (1 << (4 - col)):
                    for dy in range(scale):
                        for dx in range(scale):
                            atx, aty = x + col * scale + dx, y + row * scale + dy
                            if 0 <= atx < WIDTH and 0 <= aty < HEIGHT:
                                pixels[aty * WIDTH + atx] = color
        x += 6 * scale


def frame(title, lines, footer):
    pixels = bytearray(WIDTH * HEIGHT)
    text(pixels, 'HARPOCRATES / SCRIPTED FIGURE', 24, 18, 2, 2)
    text(pixels, title, 24, 57, 3, 3)
    for index, line in enumerate(lines):
        text(pixels, line, 24, 106 + index * 33, 3)
    text(pixels, footer, 24, 222, 2, 2)
    return pixels


def gif(path, frames):
    out = bytearray(b'GIF89a' + struct.pack('<HHBBB', WIDTH, HEIGHT, 0xF1, 0, 0) + COLORS)
    out += b'!\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00'
    for pixels in frames:
        out += b'!\xf9\x04\x04' + struct.pack('<H', 180) + b'\x00\x00'
        out += b',' + struct.pack('<HHHHB', 0, 0, WIDTH, HEIGHT, 0)
        # Literal-only GIF LZW: reset every 200 pixels so code width stays 9.
        codes = []
        for start in range(0, len(pixels), 200):
            codes.append(256)
            codes.extend(pixels[start:start + 200])
        codes.append(257)
        packed, bits, count = bytearray(), 0, 0
        for code in codes:
            bits |= code << count
            count += 9
            while count >= 8:
                packed.append(bits & 255)
                bits >>= 8
                count -= 8
        if count:
            packed.append(bits & 255)
        out.append(8)
        for start in range(0, len(packed), 255):
            block = packed[start:start + 255]
            out.append(len(block))
            out.extend(block)
        out.append(0)
    path.write_bytes(out + b';')


def png(path, pixels):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    raw = b''.join(b'\0' + pixels[y * WIDTH:(y + 1) * WIDTH] for y in range(HEIGHT))
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', WIDTH, HEIGHT, 8, 3, 0, 0, 0))
                     + chunk(b'PLTE', COLORS) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def main():
    evidence = json.loads((ROOT / 'bench/results/publication-final-20261108/summary.json').read_text())
    if not all(evidence['checks'].values()):
        raise SystemExit('Do not build figures from failed evidence')
    output = ROOT / 'docs/blog/assets'
    output.mkdir(parents=True, exist_ok=True)
    for name in ('cli', 'claude-integration'):
        html = (ROOT / 'docs/diagrams' / (name + '-reviewed.html')).read_text()
        svg = max(re.findall(r'<svg\b.*?</svg>', html, re.S), key=len)
        if 'xmlns=' not in svg[:svg.index('>')]:
            svg = svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        styles = '\n'.join(re.findall(r'<style[^>]*>(.*?)</style>', html, re.S))
        styles = styles.replace(']]>', ']]]]><![CDATA[>')
        at = svg.index('>') + 1
        svg = svg[:at] + '<style><![CDATA[' + styles + ']]></style>' + svg[at:]
        ET.fromstring(svg)  # Standalone SVG is XML, unlike its source HTML.
        (output / (name + '.svg')).write_text(svg)
    scenarios = {
        'scanner-flow': [
            ('1. PROJECT FILES', ['SCAN THE FILESYSTEM', 'PRESERVE FILE AND LINE CONTEXT'], 'ARCHITECTURE WALKTHROUGH / NOT A CLI RECORDING'),
            ('2. DETECTION RULES', ['SIGNATURE MATCHES CAN BYPASS ML', 'OTHER CANDIDATES NEED VERIFICATION'], 'NO NETWORK IN THE DETECTOR'),
            ('3. LOCAL MODEL', ['ONNX CLASSIFIES CANDIDATES', 'VERIFIED WEIGHTS / TWO PROFILES'], 'FULL CREDDATA BASELINE / THREE PASSES PER TOOL'),
            ('4. FINDINGS', ['MASKED REPORT AND EXIT STATUS', 'MISSES AND FALSE ALARMS REMAIN'], 'SCANNING DOES NOT PROVE ABSENCE OF SECRETS'),
        ],
        'redaction-flow': [
            ('1. GENERATED INPUT', ['A TOKEN-SHAPED VALUE IN A FILE', 'NO ASSOCIATED REAL ACCOUNT'], 'SCRIPTED FIGURE BASED ON SAVED FUNCTION CHECKS'),
            ('2. SAFE READ', ['THE READ TOOL RETURNS A PLACEHOLDER', 'THE ORIGINAL FILE STAYS UNCHANGED'], 'PRODUCTION READ FUNCTION / REGEX FIXTURE'),
            ('3. REQUEST SCAN', ['DETECTED VALUE BECOMES A PLACEHOLDER', 'AUTH HEADERS ARE PRESERVED'], 'RECEIVER AND LOCAL MODEL INPUT CAPTURED'),
            ('4. LOCAL RECORDS', ['HOOK REFUSAL ALONE LEAVES A TRANSCRIPT', 'PRIVATE MODE MUST BE CHOSEN UP FRONT'], 'CHECK SETTINGS / TRANSCRIPT / REQUEST SEPARATELY'),
        ]}
    for name, scenes in scenarios.items():
        frames = [frame(*scene) for scene in scenes]
        gif(output / (name + '.gif'), frames)
        png(output / (name + '.png'), frames[-1])
        (output / (name + '.txt')).write_text('\n\n'.join('\n'.join((a, *b, c)) for a, b, c in scenes) + '\n')
    print('Wrote two validated SVG exports and scripted GIFs with PNG/text fallbacks.')


if __name__ == '__main__':
    main()
