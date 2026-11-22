"""Transmission forward-and-reverse timing table from matched full batches."""


def write_table(document, output):
    from benchmarks.case_study_2.distribution_gradient_accuracy import (
        table_groups,
        table,
    )

    cases, groups = table_groups(document, "transmission")
    text = table("transmission", cases, groups, "time")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "transmission_gradient_time.tex"
    path.write_text(text)
    return path
