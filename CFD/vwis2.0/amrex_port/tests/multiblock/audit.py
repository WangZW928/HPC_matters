#!/usr/bin/env python3
"""Generated 3-D Plot3D tiling through the production general-flow driver."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


CELLS = (6, 8, 10)
SPLITS = ((0, 3, 6), (0, 4, 8), (0, 5, 10))
AXES = ((1, 2, 3), (3, -1, 2), (2, 3, -1), (-1, -3, 2),
        (-3, 2, -1), (2, -1, -3), (-2, 1, 3), (1, -3, 2))
COLUMNS = ('Fx', 'Fy', 'Fz', 'u', 'v', 'w', 'P_half', 'P_aligned', 'Fy_top')


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def position(index):
    x, y, z = [i / n for i, n in zip(index, CELLS)]
    walls = math.sin(math.pi * y)
    return (x + 0.024 * walls * math.sin(2 * math.pi * z),
            y + 0.018 * walls * math.cos(2 * math.pi * x),
            z + 0.020 * walls * math.sin(2 * math.pi * x))


def block_records(blocks, displace=False):
    for b, (low, high, axes) in enumerate(blocks):
        counts = tuple(high[abs(d) - 1] - low[abs(d) - 1] + 1 for d in axes)
        points = []
        for k, j, i in itertools.product(*(range(n) for n in counts[::-1])):
            index = list(low)
            for local, sign, n in zip((i, j, k), axes, counts):
                global_axis = abs(sign) - 1
                index[global_axis] += local if sign > 0 else n - 1 - local
            p = list(position(index))
            if displace and b == 1 and tuple(index) == (0, 0, 5):
                p[0] += 0.01
            points.append(p)
        yield counts, [p[c] for c in range(3) for p in points]


def write_topology(path, blocks):
    path.write_text(str(len(blocks)) + '\n' + ''.join(
        ' '.join(map(str, (*lo, *axes))) + '\n' for lo, _, axes in blocks))


def write_grid(path, blocks, endian=None, displace=False):
    records = list(block_records(blocks, displace))
    if not endian:
        with path.open('w') as out:
            print(len(records), file=out)
            for counts, _ in records:
                print(*counts, file=out)
            for _, values in records:
                out.write('\n'.join(f'{v:.17e}'.replace('e', 'D') for v in values) + '\n')
        return
    with path.open('wb') as out:
        def record(kind, values):
            payload = struct.pack(f'{endian}{len(values)}{kind}', *values)
            length = struct.pack(f'{endian}I', len(payload))
            out.write(length + payload + length)
        record('i', [len(records)])
        record('i', [n for dims, _ in records for n in dims])
        for _, values in records:
            record('d', values)


def load_fields(path):
    values = np.empty((*CELLS, len(COLUMNS)))
    seen = set()
    with path.open(newline='') as source:
        for row in csv.DictReader(source):
            index = tuple(int(row[c]) for c in ('i', 'j', 'k'))
            check(index not in seen, 'duplicate logical cell in output')
            seen.add(index)
            values[index] = [float(row[c]) for c in COLUMNS]
    check(len(seen) == math.prod(CELLS) and np.isfinite(values).all(), 'incomplete finite output')
    return values


def conservation(fields, blocks):
    faces = [np.concatenate((fields[..., 0], fields[:1, :, :, 0]), axis=0),
             np.concatenate((fields[..., 1], fields[:, -1:, :, 8]), axis=1),
             np.concatenate((fields[..., 2], fields[:, :, :1, 2]), axis=2)]
    balances = []
    transfer = [0., 0., 0.]
    for lo, hi, _ in blocks:
        terms = []
        for d, face in enumerate(faces):
            low = [slice(a, b) for a, b in zip(lo, hi)]
            high = low.copy()
            low[d], high[d] = lo[d], hi[d]
            terms.extend([float(face[tuple(high)].sum()), -float(face[tuple(low)].sum())])
            if hi[d] != CELLS[d]:
                transfer[d] += float(np.abs(face[tuple(high)]).sum())
        balances.append(math.fsum(terms))
    check(max(abs(v) for v in balances) < 1e-12, 'original-block net flux does not balance')
    check(min(transfer) > 1e-6, 'expected nonzero flux across all three logical block interfaces')
    return balances, transfer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--mpi-exec')
    parser.add_argument('--ranks', type=int, default=1)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='multiblock-', dir=args.work.resolve()))
    print(f'Multiblock audit artifacts: {work}', flush=True)
    ranges = [list(zip(points, points[1:])) for points in SPLITS]
    blocks = [(tuple(v[0] for v in corners), tuple(v[1] for v in corners), axes)
              for corners, axes in zip(itertools.product(*ranges), AXES)]
    mono = [((0, 0, 0), CELLS, (1, 2, 3))]
    for name, mapped in [('whole', mono), ('blocks', blocks), ('reordered', blocks[::-1]), ('missing', blocks[:-1])]:
        write_topology(work / f'{name}.topology', mapped)
        write_grid(work / f'{name}.grid', mapped)
    for endian, name in [('<', 'little'), ('>', 'big')]:
        write_grid(work / f'{name}.grid', blocks, endian)
    write_grid(work / 'cracked.grid', blocks, displace=True)
    wrong = list(blocks)
    lo, hi, axes = wrong[1]
    wrong[1] = ((lo[0], lo[1], lo[2] - 1), hi, axes)
    write_topology(work / 'overlap.topology', wrong)
    wrong[1] = ((lo[0], lo[1], lo[2] + 1), hi, axes)
    write_topology(work / 'gap.topology', wrong)
    wrong[1] = (lo, hi, (1, -1, 3))
    write_topology(work / 'bad_axis.topology', wrong)

    launcher = [args.mpi_exec, '-n', str(args.ranks)] if args.mpi_exec else []

    def run(name, grid, topology, *extra, failure=None, binary=False):
        output = work / name
        output.mkdir()
        command = launcher + [str(args.exe.resolve()), 'avwis.steps=4', 'avwis.dt=.005',
            'avwis.periodic=1 0 1',
            'avwis.velocity_boundary=periodic periodic no_slip no_slip periodic periodic',
            f'avwis.grid_file={work / (grid + ".grid")}',
            f'avwis.grid_topology={work / (topology + ".topology")}',
            'avwis.grid_format=' + ('plot3d_fortran' if binary else 'plot3d_text'),
            'avwis.max_grid_size=32',
            f'avwis.report_file={output / "report.json"}',
            f'avwis.field_file={output / "fields.csv"}', *extra]
        result = subprocess.run(command, cwd=output, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=90)
        (output / 'run.log').write_text(result.stdout)
        if failure:
            check(result.returncode != 0 and failure in result.stdout, f'{name}: {result.stdout}')
            check(not (output / 'fields.csv').exists(), f'{name} published invalid flow')
            return None
        check(result.returncode == 0, f'{name}: {result.stdout}')
        report = json.loads((output / 'report.json').read_text())
        check(report['ranks'] == args.ranks, 'unexpected MPI rank count')
        return report, load_fields(output / 'fields.csv') if (output / 'fields.csv').exists() else None

    whole, reference = run('mono', 'whole', 'whole')
    split, fields = run('split', 'blocks', 'blocks')
    check(whole['box_count'] == 1 and split['box_count'] == 8, 'original blocks must control runtime boxes')
    for metadata, (lo, hi, axes) in zip(split['grid_blocks'], blocks):
        check(metadata['lower'] == list(lo) and metadata['axes'] == list(axes) and
              metadata['node_counts'] == [hi[abs(a)-1]-lo[abs(a)-1]+1 for a in axes],
              'incorrect recorded original topology')
    check(len(split['grid_blocks']) == len(blocks), 'original block metadata missing')
    error = float(np.max(np.abs(fields - reference)))
    check(error < 1e-10, f'one-block and multiblock evolved fields differ by {error}')
    balances, transfer = conservation(fields, blocks)
    for name in ('little', 'big'):
        report, variant = run(name, name, 'blocks', binary=True)
        check(report['grid_fingerprint'] == split['grid_fingerprint'], 'encoding changed mesh identity')
        check(np.max(np.abs(fields - variant)) < 1e-10, f'{name}: binary field mismatch')

    checkpoint = work / 'split_checkpoint'
    run('checkpoint', 'blocks', 'blocks', 'avwis.stop_after=2', f'avwis.checkpoint_file={checkpoint}')
    resumed, continued = run('resumed', 'big', 'blocks', f'avwis.restart_file={checkpoint}',
                             'avwis.max_grid_size=2', binary=True)
    check(resumed['initial_step'] == 2 and resumed['box_count'] > split['box_count'] and
          np.max(np.abs(fields - continued)) < 1e-10,
          'multiblock restart changed state')
    run('reject-order', 'reordered', 'reordered', f'avwis.restart_file={checkpoint}', failure='contract mismatch')
    run('reject-crack', 'cracked', 'blocks', failure='nonconformal Plot3D interface')
    run('reject-gap', 'blocks', 'gap', failure='gap in Plot3D')
    run('reject-missing-block', 'missing', 'missing', failure='gap in Plot3D')
    run('reject-overlap', 'blocks', 'overlap', failure='overlapping Plot3D')
    run('reject-axis', 'blocks', 'bad_axis', failure='axes are not a permutation')

    print(json.dumps({'status': 'PASS', 'maximum_field_difference': error,
                      'per_block_net_volume_flux': balances, 'interface_unsigned_flux': transfer}))


if __name__ == '__main__':
    main()
