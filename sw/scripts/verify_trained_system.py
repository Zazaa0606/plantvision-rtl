"""Check both system variants against a scalar oracle, using only local fixtures.

Run with --fixtures DIR --runs DIR after running run_system_demo.py for
pa1 and pa2 into DIR/pa1 and DIR/pa2. No report scores or developer frames
are used to calculate expectations. Temporary layer data stays outside Git.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
MODEL = {"conv1_w8": 108, "conv1_b32": 4, "conv2_w8": 288, "conv2_b32": 8,
         "fc_w8": 16, "fc_b32": 2, "conv_q24_m32": 2}
FONT = {
    "A": (14, 17, 17, 31, 17, 17, 17),
    "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (31, 4, 4, 4, 4, 4, 31),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    " ": (0,) * 7,
}


def require(ok, message):
    """Raise even under python -O when a contract check fails."""
    if not ok:
        raise ValueError(message)


def words(folder, name, count):
    """Decode fixed-width two's complement hex, rejecting bad sizes."""
    width = 8 if name.endswith("8") else 32
    lines = (folder / f"{name}.mem").read_text(encoding="ascii").splitlines()
    require(len(lines) == count and all(re.fullmatch(r"[a-f0-9]{%d}" % (width // 4), x)
                                        for x in lines), f"invalid ROM {name}")
    sign = 1 << (width - 1)
    return [(int(x, 16) ^ sign) - sign for x in lines]


def ppm(path, width, height):
    """Read the exact binary P6 format used by the system harness."""
    raw = path.read_bytes()
    header = f"P6\n{width} {height}\n255\n".encode()
    require(raw.startswith(header) and len(raw) == len(header) + width * height * 3,
            f"unexpected PPM format in {path.name}")
    return raw[len(header):]


def add_product(acc, x, weight):
    """Check every signed INT32 prefix, including sums that later cancel."""
    value = acc + x * weight
    if not -(1 << 31) <= value < (1 << 31):
        raise OverflowError("ordered MAC overflow")
    return value


def conv(image, side, channels, weights, biases, multiplier):
    """Return both raw sums and rounded activations for a padded 3x3 kernel."""
    sums = []
    for oc, bias in enumerate(biases):
        for y in range(side):
            for x in range(side):
                acc = bias
                for ic in range(channels):
                    for ky in range(3):
                        for kx in range(3):
                            row, col = y + ky - 1, x + kx - 1
                            if 0 <= row < side and 0 <= col < side:
                                v = image[(ic * side + row) * side + col]
                                w = weights[(oc * channels + ic) * 9 + ky * 3 + kx]
                                acc = add_product(acc, v, w)
                sums.append(acc)
    return sums, [min(127, (max(a, 0) * multiplier + (1 << 23)) >> 24) for a in sums]


def golden(image, model):
    """Evaluate CHW to two signed class scores using Python integers."""
    m1, m2 = model["conv_q24_m32"]
    require(min(m1, m2) > 0, "invalid Q24")
    a1, q1 = conv(image, 32, 3, model["conv1_w8"], model["conv1_b32"], m1)
    pool = [max(q1[i], q1[i+1], q1[i+32], q1[i+33])
            for row in range(0, 128, 2) for i in range(32 * row, 32 * row + 32, 2)]
    a2, q2 = conv(pool, 16, 4, model["conv2_w8"], model["conv2_b32"], m2)
    gap = [(sum(q2[i:i+256]) + 128) // 256 for i in range(0, 2048, 256)]
    scores = []
    for k, acc in enumerate(model["fc_b32"]):
        for j, value in enumerate(gap):
            acc = add_product(acc, value, model["fc_w8"][8*k+j])
        scores.append(acc)
    return dict(acc1=a1, q1=q1, pooled=pool, acc2=a2, q2=q2, gap=gap, scores=scores)


def run_tb(rtl_root, folder, sid, expected):
    """Build and simulate both system configurations with registered ROMs."""
    sources = sorted((rtl_root / "rtl").glob("*/*.sv"))
    with TemporaryDirectory(prefix="pv-replay-") as tmp:
        work = Path(tmp)
        for name in [*MODEL, "train_sample_chw8"]:
            (work / f"{name}.mem").symlink_to(folder / f"{name}.mem")
        for name, values in expected.items():
            bits = 32 if name in ("acc1", "acc2", "scores") else 8
            (work / f"{name}.hex").write_text(
                "".join(f"{v & ((1 << bits)-1):0{bits//4}x}\n" for v in values), encoding="ascii")
        for flags in (["-DPA1"], []):
            subprocess.run(["iverilog", "-g2012", *flags, "-s", "tb_trained_system",
                            "-o", "run.vvp", *sources, ROOT / "tb/tb_trained_system.sv"],
                           cwd=work, check=True, timeout=60)
            subprocess.run(["vvp", "run.vvp", f"+sample={sid}"], cwd=work, check=True, timeout=180)


def check_frame(frame, rgb, cls):
    """Compare RGB444 expansion and the entire 150x14 result glyph region."""
    for y in range(320):
        for x in range(320):
            i = 3 * ((y // 10) * 32 + x // 10)
            j = 3 * ((100 + y) * 640 + 32 + x)
            require(frame[j:j+3] == bytes(17 * (v >> 4) for v in rgb[i:i+3]),
                    f"image mismatch at {x},{y}")
    text = ("HEALTHY", "DISEASED")[cls].ljust(10)
    bg = (bytes((17, 170, 68)), bytes((204, 34, 34)))[cls]
    for y in range(14):
        for x in range(150):
            row = FONT[text[x // 15]][y // 2]
            want = b"\xff\xff\xff" if row & (16 >> ((x % 15) // 3)) else bg
            j = ((220 + y) * 640 + 390 + x) * 3
            require(frame[j:j+3] == want, f"label mismatch at {x},{y}")


def check_runs(runs, samples):
    """Validate demo logs, result frames, cross-variant equality and recovery."""
    reference = {}
    for variant, cycles in (("pa1", 573501), ("pa2", 114749)):
        out = runs / variant
        log = (out / "demo.log").read_text().splitlines()
        jobs = [line for line in log if line.startswith("CNN_DONE")]
        require(len(jobs) == 3 and "INVALID_ID_PASS no ROM access" in log and
                "SYSTEM_DEVELOPER_DEMO_PASS frames=11 reset_recovery=PASS" in log,
                f"{variant} incomplete demo")
        for i, (sid, name) in enumerate(((0, "sample0"), (1, "sample1"), (0, "recovered_sample0"))):
            rgb, (a, b), cls = samples[sid]
            require(jobs[i] == f"CNN_DONE sample={sid} scores={a},{b} class={cls} cycles={cycles}",
                    f"{variant} job {i} mismatch")
            frame = ppm(out / "frames" / f"{name}.ppm", 640, 480)
            check_frame(frame, rgb, cls)
            require(reference.setdefault(sid, frame) == frame, f"{variant} {name} frame differs")
            print(f"VGA_PASS {variant} {name} image=102400 label=2100")
    print("FRAME_EQUAL_PASS pa1=pa2 recovery=sample0")


def main():
    """Verify two local samples, with an optional separate RTL checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--rtl-root", type=Path, default=ROOT)
    args = parser.parse_args()
    fixtures = args.fixtures.resolve()
    report = json.loads((fixtures / "report.json").read_text())
    require(report["official_test_used"] is False, "expected TRAIN-only handoff")
    cases = sorted(report["cases"], key=lambda c: c["truth_class"])
    require([c["truth_class"] for c in cases] == [0, 1], "expected one sample per class")
    samples = []
    for sid, case in enumerate(cases):
        folder = fixtures / f"train_truth_{sid}"
        model = {k: words(folder, k, size) for k, size in MODEL.items()}
        require(model["conv_q24_m32"] == report["q24"], "Q24 mismatch")
        hashes = {f"{k}.mem": sha256((folder / f"{k}.mem").read_bytes()).hexdigest() for k in MODEL}
        require(hashes == report["model_rom_sha256"], "shared model mismatch")
        for name, key in (("source_rgb32.ppm", "rgb_sha256"), ("train_sample_chw8.mem", "image_rom_sha256")):
            require(sha256((folder / name).read_bytes()).hexdigest() == case[key], f"{name} mismatch")
        rgb = ppm(folder / "source_rgb32.ppm", 32, 32)
        image = [v - 128 for c in range(3) for v in rgb[c::3]]
        require(image == words(folder, "train_sample_chw8", 3072), "RGB/CHW mismatch")
        expected = golden(image, model)
        a, b = expected["scores"]
        cls = int(b > a)
        print(f"GOLDEN sample={sid} scores={a},{b} class={cls}", flush=True)
        require([a, b] == case["scores"] and cls == case["predicted_class"] == sid,
                f"sample {sid} differs from report or truth")
        samples.append((rgb, (a, b), cls))
        run_tb(args.rtl_root.resolve(), folder, sid, expected)
    check_runs(args.runs, samples)
    print("TRAINED_REPLAY_PASS samples=2 variants=2")


if __name__ == "__main__":
    main()
