#!/usr/bin/env python3
"""Dump CaloChallenge XML geometry into JSON/NPZ files."""

from __future__ import annotations

import argparse
from pathlib import Path

from calo_geometry import CaloChallengeGeometry, DATASET_GEOMETRY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and dump local CaloChallenge XML geometry.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--geometry-dir",
        type=str,
        default="geometry",
        help="Directory containing XMLHandler.py and CaloChallenge XML files.",
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_GEOMETRY),
        default="dataset_1_photons",
        help="Dataset geometry preset.",
    )
    parser.add_argument(
        "--geometry-xml",
        type=str,
        default=None,
        help="Optional XML path. If set, --particle is required.",
    )
    parser.add_argument(
        "--particle",
        type=str,
        default=None,
        help="Particle name used with --geometry-xml.",
    )
    parser.add_argument(
        "--geometry-coordinates",
        choices=["alpharz", "etaphi_rz"],
        default="alpharz",
        help="Coordinate representation to dump.",
    )
    parser.add_argument(
        "--layer-z-file",
        type=str,
        default=None,
        help="Optional JSON file with {'z_centers': [...]} for layer depth.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="geometry_dumps",
        help="Directory where geometry_summary.json and arrays are written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    geom = CaloChallengeGeometry.from_xml(
        geometry_dir=args.geometry_dir,
        dataset=args.dataset,
        coordinate_mode=args.geometry_coordinates,
        geometry_xml=args.geometry_xml,
        particle=args.particle,
        layer_z_file=args.layer_z_file,
    )
    geom.validate()
    out_dir = Path(args.output_dir)
    geom.dump_geometry(out_dir)
    print(f"Dumped {geom.total_voxels} voxels across {len(geom.layer_sizes)} layers to {out_dir}")


if __name__ == "__main__":
    main()
