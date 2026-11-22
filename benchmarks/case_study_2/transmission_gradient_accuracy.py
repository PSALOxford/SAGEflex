"""Independent pandapower derivatives and transmission gradient agreement."""

import numpy as np


def external_transmission(
    scales, *, reference, setup, load_rows, order, rated, normalization
):
    from pandapower.pypower.newtonpf import newtonpf

    injection = reference.nominal_power.copy()
    np.add.at(
        injection,
        load_rows,
        ((1 - scales) * setup["nominal_load_kVA"])[setup["active_loads"]]
        / (1000 * setup["base_mva"]),
    )
    voltage, success, *_ = newtonpf(
        reference.ybus,
        injection,
        reference.voltage_initial.copy(),
        reference.ref,
        reference.pv,
        reference.pq,
        reference.ppci,
        reference.options,
    )
    current = reference.ybus @ voltage
    slack_kW = (
        (voltage[reference.ref] * np.conj(current[reference.ref])).real.sum()
        * setup["base_mva"]
        * 1000.0
    )
    magnitudes = np.abs(voltage[order])
    return (
        bool(success),
        magnitudes,
        slack_kW / normalization + 0.1 * magnitudes[rated].mean(),
    )


def write_table(document, output):
    from benchmarks.case_study_2.distribution_gradient_accuracy import (
        table_groups,
        table,
    )

    cases, groups = table_groups(document, "transmission")
    text = table("transmission", cases, groups, "accuracy")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "transmission_gradient_accuracy.tex"
    path.write_text(text)
    return path
