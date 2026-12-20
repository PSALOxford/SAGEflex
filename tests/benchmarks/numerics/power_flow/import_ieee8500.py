"""Export the frozen GradMA IEEE8500 circuit and its bus-level drawing inputs.

Run OpenDSS only on a temporary copy: compiling a DSS circuit can create files.
The source and reference directories are read-only inputs to this script.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from dss import DSS
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def expanded_bus_positions(topology):
    """Retain the native backbone and expand actual LV secondary/load pairs.

    Adapted from GradMA/revision_figures.ipynb, cell
    ieee8500-100000-bus-topology-plot. Coordinates are schematic, not distances.
    """
    native = topology['xy']
    positions = native.copy()
    primary = topology['service_primary']
    phases = topology['bus_primary_phase']
    low_voltage = primary >= 0
    directions = np.zeros_like(positions)
    fixed_indices = np.flatnonzero(~low_voltage)
    _, inverse, counts = np.unique(positions[fixed_indices], axis=0,
                                    return_inverse=True, return_counts=True)
    for group in np.flatnonzero(counts > 1):
        indices = fixed_indices[inverse == group]
        angles = np.arange(len(indices)) * 2 * np.pi / len(indices)
        positions[indices] += .00045 * np.column_stack([np.cos(angles), np.sin(angles)])
    adjacency = [[] for _ in positions]
    for first, second in topology['edges']:
        adjacency[first].append(second)
        adjacency[second].append(first)
    phase_vectors = np.asarray([[0., 0.], [-.92, -.40], [-.05, 1.], [.92, -.40]])
    phase_vectors[1:] /= np.linalg.norm(phase_vectors[1:], axis=1, keepdims=True)
    options = sorted(
        [(radius, angle) for radius in [.050, .0475, .0525, .045, .055, .0575, .060]
         for angle in np.deg2rad([0, 4, -4, 8, -8, 12, -12, 16, -16, 20, -20, 24, -24, 28, -28])],
        key=lambda pair: abs(pair[0] - .05) + .012 * abs(pair[1]),
    )
    radii, angles = np.asarray(options).T
    fixed = positions[~low_voltage]
    placed = []
    for load_bus in np.unique(topology['agent_bus']):
        upstream, phase = int(primary[load_bus]), int(phases[load_bus])
        secondary, = [bus for bus in adjacency[load_bus] if low_voltage[bus]]
        base = phase_vectors[phase]
        candidates = np.column_stack([
            np.cos(angles) * base[0] - np.sin(angles) * base[1],
            np.sin(angles) * base[0] + np.cos(angles) * base[1],
        ])
        load_positions = native[upstream] + radii[:, None] * candidates
        secondary_positions = native[upstream] + .35 * radii[:, None] * candidates
        tree = cKDTree(np.vstack([fixed, np.asarray(placed).reshape(-1, 2)]))
        load_shortfall = np.maximum(.0025 - tree.query(load_positions)[0], 0) / .0025
        secondary_shortfall = np.maximum(.0025 - tree.query(secondary_positions)[0], 0) / .0025
        preferred_angle = np.deg2rad(((upstream * 31 + phase * 47) % 37) - 18)
        score = ((radii - .05) / .01) ** 2 + .35 * ((angles - preferred_angle) / np.deg2rad(14)) ** 2
        score += 12 * (load_shortfall ** 2 + secondary_shortfall ** 2)
        selected = np.argmin(score)
        positions[load_bus] = load_positions[selected]
        positions[secondary] = secondary_positions[selected]
        directions[[load_bus, secondary]] = candidates[selected]
        placed.extend([positions[load_bus], positions[secondary]])
    return positions, directions


def export(source, reference, topology_path, output):
    source, reference = source.resolve(), reference.resolve()
    topology_path, output = topology_path.resolve(), output.resolve()
    metadata = json.loads((reference / 'metadata.json').read_text())
    with np.load(reference / 'network.npz') as archive:
        model = dict(archive)
    with np.load(topology_path) as archive:
        topology = dict(archive)
    nodes = json.loads((reference / 'nodes.json').read_text())
    assert nodes == topology['electrical_node_names'].tolist()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='sageflex-ieee8500-') as scratch:
        copied_source = Path(scratch) / 'original'
        shutil.copytree(source, copied_source)
        context = DSS.NewContext()
        context.AllowChangeDir = False
        context.Text.Command = f'compile [{copied_source}/Master-unbal.dss]'
        circuit = context.ActiveCircuit
        load = circuit.Loads.First
        while load:
            active_power, reactive_power = circuit.Loads.kW, circuit.Loads.kvar
            circuit.Loads.kW = active_power * metadata['background_load_multiplier']
            circuit.Loads.kvar = reactive_power * metadata['background_load_multiplier']
            load = circuit.Loads.Next
        context.Text.Command = 'set maxiterations=100 maxcontroliter=100 loadmult=1'
        context.Text.Command = 'solve'
        assert circuit.Solution.Converged and circuit.Solution.ControlActionsDone
        context.Text.Command = 'set controlmode=off'
        context.Text.Command = 'batchedit load..* vminpu=0.01 vmaxpu=100'
        context.Text.Command = 'set tolerance=0.0000000001'
        context.Text.Command = 'solve'
        assert circuit.Solution.Converged
        assert list(circuit.YNodeOrder) == nodes
        reference_voltage = circuit.YNodeVarray.view(np.complex128).copy()
        reference_source_power = -np.asarray(circuit.TotalPower)
        np.testing.assert_allclose(reference_voltage / model['voltage_bases'],
                                   model['reference_voltage_pu'], rtol=1e-7, atol=1e-7)
        node_indices = {node.casefold(): index for index, node in enumerate(nodes)}
        branch_rows, branch_columns, branch_coefficients = [], [], []
        branch_names = []
        branch_buses = []
        branch_voltage_indices = []
        for element in circuit.AllElementNames:
            if element.split('.')[0].lower() not in ('line', 'reactor'):
                continue
            circuit.SetActiveElement(element)
            branch = circuit.ActiveCktElement
            if not branch.Enabled:
                continue
            terminal_nodes = np.asarray(branch.NodeOrder).reshape(branch.NumTerminals, branch.NumConductors)
            indices = [node_indices[f'{bus.split(".")[0]}.{node}'.casefold()] if node else -1
                       for bus, conductor_nodes in zip(branch.BusNames, terminal_nodes)
                       for node in conductor_nodes]
            primitive = branch.Yprim.view(np.complex128).reshape(len(indices), len(indices), order='F')
            for conductor, node in enumerate(terminal_nodes[0]):
                if node == 0:
                    continue
                for column, coefficient in enumerate(primitive[conductor]):
                    if indices[column] >= 0 and coefficient != 0:
                        branch_rows.append(len(branch_names) * 3 + int(node) - 1)
                        branch_columns.append(indices[column])
                        branch_coefficients.append(coefficient)
            branch_names.append(element)
            branch_buses.append([bus.split('.')[0].lower() for bus in branch.BusNames[:2]])
            voltage_indices = np.zeros(3, dtype=np.int32)
            for conductor, node in enumerate(terminal_nodes[0]):
                if node:
                    voltage_indices[int(node) - 1] = indices[conductor]
            branch_voltage_indices.append(voltage_indices)
        load = circuit.Loads.First
        while load:
            circuit.ActiveCktElement.Enabled = False
            load = circuit.Loads.Next
        context.YMatrix.BuildYMatrixD(2, True)
        coefficients, indices, offsets = context.YMatrix.getYSparse()
        admittance = sparse.csc_matrix((coefficients, indices, offsets), shape=(len(nodes), len(nodes)))
        # Y includes the voltage source's Norton shunt. Slack import counts
        # only the feeder current, so remove that source stamp at its boundary.
        source_admittance = admittance[:3, :3].toarray()
        circuit.SetActiveElement('Vsource.source')
        source_primitive = circuit.ActiveCktElement.Yprim.view(np.complex128).reshape(6, 6, order='F')
        source_admittance -= source_primitive[:3, :3]
    bases = model['voltage_bases']
    normalized = sparse.diags(bases[3:]) @ admittance[3:, 3:] @ sparse.diags(bases[3:]) / 1000
    expected = sparse.load_npz(reference / 'y_normalized.npz')
    difference = (normalized - expected).tocoo()
    assert np.max(np.abs(difference.data), initial=0) < 1e-7
    sparse.save_npz(output / 'y_normalized.npz', expected)
    current_operator = sparse.csr_matrix(
        (branch_coefficients, (branch_rows, branch_columns)), shape=(3 * len(branch_names), len(nodes)))
    sparse.save_npz(output / 'branch_current.npz', current_operator)
    positions, directions = expanded_bus_positions(topology)
    bus_index = {name: index for index, name in enumerate(topology['bus_names'])}
    model.update(
        source_admittance=source_admittance,
        source_to_load_admittance=admittance[:3, 3:].toarray(),
        node_names=np.asarray(nodes), node_bus=topology['electrical_node_bus'],
        node_conductors=topology['electrical_node_conductor'],
        bus_names=topology['bus_names'], bus_positions=positions, bus_directions=directions,
        bus_primary_phase=topology['bus_primary_phase'],
        line_bus_pairs=np.asarray([[bus_index[a], bus_index[b]] for a, b in branch_buses]),
        transformer_bus_pairs=topology['edges'][topology['edge_kind'] == 'transformer'],
        branch_names=np.asarray(branch_names),
        reference_branch_current_A=np.asarray(current_operator @ reference_voltage).reshape(-1, 3),
        branch_voltage_indices=np.asarray(branch_voltage_indices),
        reference_source_power_kVA=reference_source_power,
    )
    np.savez_compressed(output / 'network.npz', **model)
    metadata['imported_sources'] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [reference / 'network.npz', reference / 'y_normalized.npz', topology_path]
    }
    metadata['drawing'] = 'GradMA bus-level LV-expanded layout; schematic offsets do not change the electrical network.'
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Exported {len(nodes)} conductor nodes and {len(branch_names)} line/reactor branches to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--topology', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    export(arguments.source, arguments.reference, arguments.topology, arguments.output)
