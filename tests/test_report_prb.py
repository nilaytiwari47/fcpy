"""Test of prb project."""

import shutil
from pathlib import Path

from tests import info
from tests import utils as ut
from tests.test_prb import (
    test_asset_options,
    test_asset_portfolio,
    test_bachelier_model,
    test_brownian_drift_ou_generator,
    test_data_functions,
    test_exp_brownian_drift_generator,
    test_exp_brownian_generator,
    test_interest_rate_options,
    test_kalman_filter,
    test_multi_ou_generator,
    test_poisson_generator,
    test_stats,
)


def make_report(output_dir: Path, report_dir: Path):
    """Make the report of the project."""
    reports = [
        test_asset_options.make_report_black(output_dir),
        test_asset_options.make_report_determ(output_dir),
        test_asset_portfolio.make_report_black(output_dir),
        test_asset_portfolio.make_report_determ(output_dir),
        test_bachelier_model.make_report_determ(output_dir),
        test_bachelier_model.make_report_generator(output_dir),
        test_bachelier_model.make_report_rn(output_dir),
        test_brownian_drift_ou_generator.make_report(output_dir),
        test_data_functions.make_report(output_dir),
        test_exp_brownian_drift_generator.make_report(output_dir),
        test_exp_brownian_generator.make_report(output_dir),
        test_interest_rate_options.make_report_determ(output_dir),
        test_interest_rate_options.make_report_hull_white(output_dir),
        test_kalman_filter.make_report(output_dir),
        test_multi_ou_generator.make_report(output_dir),
        test_poisson_generator.make_report(output_dir),
        test_stats.make_report(output_dir),
    ]
    for report in reports:
        ut.save_report(report, report_dir, info.STUDENT)

    report = ut.combine_module_reports("test_prb", reports)
    ut.save_report(report, report_dir, info.STUDENT)


def make_zip(zip_dir: Path, file_name: str, sources: dict[str, str]):
    """Make zip file for the project."""
    target_path = Path(file_name)
    target_path.mkdir(parents=True, exist_ok=True)

    for src_dir, extension in sources.items():
        src_path = Path(src_dir)
        if not src_path.is_dir():
            continue

        for file in src_path.rglob(f"*{extension}"):
            # Exclude macOS metadata if present
            if file.name == ".DS_Store":
                continue

            dest_file = target_path / src_path.name / file.relative_to(src_path)
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, dest_file)

    zip_file = Path(
        shutil.make_archive(str(target_path), "zip", base_dir=str(target_path))
    )

    zip_file_path = zip_dir / zip_file.name
    print(zip_file_path)
    if zip_file_path.exists():
        zip_file_path.unlink()

    shutil.move(zip_file, zip_dir)

    # Clean up the temporary directory
    shutil.rmtree(target_path)


def test_make_report(request):
    """Make a report for the project."""
    output_dir = request.path.parent / "test_prb" / "output"
    report_dir = request.path.parent / "reports" / "test_prb"
    make_report(output_dir, report_dir)


def test_make_zip(request):
    """Make zip file for the project."""
    current_dir = request.path.parent
    file_name = f"{info.ID}_prb"
    report_dir = current_dir / "reports" / "test_prb"
    root_dir = request.config.rootpath
    source_dir = root_dir / "src/fcpy/prb"
    sources = {report_dir: ".txt", source_dir: ".py"}
    zip_dir = current_dir / "reports"
    make_zip(zip_dir, file_name, sources)
