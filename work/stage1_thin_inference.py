"""Run the five nodule folds and one lung localization fold on staged thin CT."""
from run_bamf_ct_native import run_ct
from tumor_reading_core import cli


if __name__ == "__main__":
    raise SystemExit(cli(lambda: run_ct(thin=True)))
