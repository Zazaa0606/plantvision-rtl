"""Local TRAIN-only INT8 ROM export and PA1 RTL replay (candidate D1/D2).

This script trains the existing 2-class TinyCNN on Data Gate accepted PlantVillage
COLOR official TRAIN groups ONLY, calibrates from that same TRAIN selection,
and exports signed byte-level ROMs and one resized TRAIN-derived image into
an explicit directory OUTSIDE both Git checkouts. It then runs the real PA1
SystemVerilog with those ROM words against integer_predict() scores.

D0/D1 are still NOT frozen, so this is a *provisional integration replay*,
not independent acceptance, official TEST accuracy, or deployment training.
Never point --output-dir into the research checkout or PlantVision checkout.
PlantDoc TEST and official PV TEST image content are not accessed or scored.
No generated model, source image or ROM is committed to Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
sys.path.insert(0, str(MODEL_DIR))

from int8_reference import calibrate_train_only, integer_predict
from plantvision_data_gate import CLASS_SETS, select_safe_samples
from tiny_cnn_pilot import TinyLeafCNN, load_tensors
from weight_rom_layout import build_rom_images, encode_words, write_rom_images
from pa1_full_cnn_smoke import TB


def is_inside(child: Path, parent: Path) -> bool:
    """Check resolved path containment, including the parent itself."""
    return child == parent or parent in child.parents


def assert_safe_destination(destination: Path, repo: Path, research: Path) -> None:
    """Never write to Git checkouts, or overwrite another pilot's output."""
    dst = destination.resolve()
    if is_inside(dst, repo.resolve()) or is_inside(dst, research.resolve()):
        raise ValueError("ROM output cannot be inside PlantVision or Nông Lâm checkout")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Output directory not empty; choose a fresh folder")


def create_tb(outdir: Path, scores: tuple[int, int], predicted: int,
              multiplier1: int, multiplier2: int) -> Path:
    """Materialize a developer-only RTL score checker using actual ROM words."""
    subs = {
        "__IW__": "32", "__IH__": "32",
        "__C0__": "3", "__C1__": "4", "__C2__": "8",
        "__M1__": f"{multiplier1 & 0xffffffff:08x}",
        "__M2__": f"{multiplier2 & 0xffffffff:08x}",
        "__ERROR__": "0", "__VALID__": "1",
        "__SCORE0__": f"{scores[0] & 0xffffffff:08x}",
        "__SCORE1__": f"{scores[1] & 0xffffffff:08x}",
        "__CLASS__": str(predicted),
        "__LIMIT__": "2500000",
        "__RESET_BODY__": "", "__REPEAT_BODY__": "",
        "__NAME__": "provisional_train_rom_replay",
    }
    tb = TB
    for old, new in subs.items():
        tb = tb.replace(old, new)
    rom_mapping = {
        "img.mem": "train_sample_chw8.mem",
        "c1w.mem": "conv1_w8.mem", "c1b.mem": "conv1_b32.mem",
        "c2w.mem": "conv2_w8.mem", "c2b.mem": "conv2_b32.mem",
        "fcw.mem": "fc_w8.mem", "fcb.mem": "fc_b32.mem",
    }
    for old, new in rom_mapping.items():
        if f'"{old}"' not in tb:
            raise AssertionError(f"ROM reference not present: {old}")
        tb = tb.replace(f'"{old}"', f'"{new}"')
    if "__" in tb:
        raise AssertionError("Unresolved RTL testbench template placeholder")
    target = outdir / "tb_train_rom_replay.sv"
    target.write_text(tb, encoding="ascii")
    return target


def replay(repo: Path, compiler: Path, outdir: Path, tb: Path) -> None:
    """Compile a real one-cycle ROM-backed RTL classifier and check both scores."""
    rtl = (
        "rtl/common/plantvision_mac_s8.sv",
        "rtl/common/plantvision_relu_q24.sv",
        "rtl/pa1/plantvision_conv_pa1.sv",
        "rtl/pa1/plantvision_conv1_pool_pa1.sv",
        "rtl/pa1/plantvision_tiny_cnn_pa1.sv",
    )
    vvp_file = outdir / "provisional_train_replay.vvp"
    subprocess.run(
        [str(compiler), "-g2012", "-Wall", "-s", "tb", "-o", str(vvp_file),
         *(str(repo / name) for name in rtl), str(tb)],
        cwd=outdir, check=True,
    )
    runner = compiler.with_name("vvp.exe" if compiler.suffix.lower() == ".exe" else "vvp")
    subprocess.run([str(runner), str(vvp_file)], cwd=outdir, check=True)


def main() -> int:
    """Train on approved TRAIN images, export private pilot ROMs, replay PA1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--iverilog", type=Path, default=Path("iverilog"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100 or not 1 <= args.batch_size <= 512:
        raise ValueError("Unsupported pilot training parameters")
    repo, root, output = args.repo.resolve(), args.research_root.resolve(), args.output_dir.resolve()
    assert_safe_destination(output, repo, root)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    training_rows, validation_rows, gate = select_safe_samples(root, "tomato2", args.seed)
    print(f"DATA_GATE accepted TRAIN={len(training_rows)} internal-val={len(validation_rows)}; NO TEST data", flush=True)
    label_map = {label: i for i, label in enumerate(CLASS_SETS["tomato2"])}
    dataset = load_tensors(root / "data/raw/plantvillage", training_rows, label_map)
    data = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    calibration_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = TinyLeafCNN(2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for image, label in data:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(image), label)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(label)
        mean_loss = total / len(dataset)
        losses.append(round(mean_loss, 6))
        print(f"TRAIN_ONLY_EPOCH {epoch + 1}/{args.epochs} loss={mean_loss:.6f}", flush=True)

    network = calibrate_train_only(model, calibration_loader)
    sample, true_class = dataset[0]
    with torch.no_grad():
        ids, scores = integer_predict(network, sample.unsqueeze(0))
    expected = tuple(int(s) for s in scores[0].tolist())
    prediction = int(ids[0].item())

    centered = sample.to(torch.float64) * 128.0
    if not torch.all(centered == centered.round()) or torch.any(centered < -128) or torch.any(centered > 127):
        raise AssertionError("TRAIN-derived sample is not exact centered RGB8")
    source_words = centered.to(torch.int64).reshape(-1).tolist()
    roms = build_rom_images(network)
    roms["train_sample_chw8.mem"] = encode_words(source_words, 8)
    write_rom_images(roms, output, repo)
    tb = create_tb(output, expected, prediction, network.conv1.multiplier, network.conv2.multiplier)
    print(f"TRAIN_ROM_READY files={len(roms)} score0={expected[0]} score1={expected[1]} class={prediction}", flush=True)
    replay(repo, args.iverilog, output, tb)

    manifest = {
        "status": "PROVISIONAL_TRAIN_ONLY_ROM_RTL_REPLAY_NOT_D2_ACCEPTANCE",
        "class_set": "tomato2",
        "classes": list(CLASS_SETS["tomato2"]),
        "dataset_scope": "PV COLOR official TRAIN grouped only, no official TEST or PlantDoc",
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "train_count": len(training_rows),
        "unused_internal_val_count": len(validation_rows),
        "training_losses": losses,
        "data_gate_status": gate.get("status"),
        "sample_source_path_sha256": hashlib.sha256(training_rows[0].relative_path.encode()).hexdigest(),
        "truth_class": int(true_class), "predicted_class": prediction,
        "raw_integer_scores": list(expected),
        "q24": [network.conv1.multiplier, network.conv2.multiplier],
        "rom_sha256": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in sorted(roms)
        },
        "rtl_path": "Conv1->Pool->Conv2->GAP->FC->Argmax",
        "rtl_replay": "PASS_Icarus_provisional_author_generated_bench",
        "test_split_used": False, "d0_d1_d2_approved": False,
    }
    (output / "provisional_replay_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("PA1_TRAIN_ROM_REPLAY_PASS provisional_only=True", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())