"""Test of cfl project."""

import shutil
from pathlib import Path

from tests import info
from tests import utils as ut
from tests.test_cfl import (
    test_asset_model,
    test_asset_options,
    test_black_model,
    test_brownian_drift_generator,
    test_brownian_generator,
    test_data_functions,
    test_hull_white_model,
    test_interest_rate_model,
    test_interest_rate_options,
    test_interest_rate_portfolio,
    test_multi_brownian_generator,
    test_ou_generator,
    test_stats,
)


def make_report(output_dir: Path, report_dir: Path):
    """Make the report of the project."""
    reports = [
        test_asset_model.make_report(output_dir),
        test_asset_options.make_report_black(output_dir),
        test_asset_options.make_report_determ(output_dir),
        test_black_model.make_report_determ(output_dir),
        test_black_model.make_report_generator(output_dir),
        test_black_model.make_report_rn(output_dir),
        test_brownian_drift_generator.make_report(output_dir),
        test_brownian_generator.make_report(output_dir),
        test_data_functions.make_report(output_dir),
        test_hull_white_model.make_report_determ(output_dir),
        test_hull_white_model.make_report_generator(output_dir),
        test_hull_white_model.make_report_rn(output_dir),
        test_interest_rate_model.make_report(output_dir),
        test_interest_rate_options.make_report_determ(output_dir),
        test_interest_rate_options.make_report_hull_white(output_dir),
        test_interest_rate_portfolio.make_report_determ(output_dir),
        test_interest_rate_portfolio.make_report_hull_white(output_dir),
        test_multi_brownian_generator.make_report(output_dir),
        test_ou_generator.make_report(output_dir),
        test_stats.make_report(output_dir),
    ]
    for report in reports:
        ut.save_report(report, report_dir, info.STUDENT)

    report = ut.combine_module_reports("test_cfl", reports)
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
    output_dir = request.path.parent / "test_cfl" / "output"
    report_dir = request.path.parent / "reports" / "test_cfl"
    make_report(output_dir, report_dir)


def test_make_zip(request):
    """Make zip file for the project."""
    current_dir = request.path.parent
    file_name = f"{info.ID}_cfl"
    report_dir = current_dir / "reports" / "test_cfl"
    root_dir = request.config.rootpath
    source_dir = root_dir / "src/fcpy/cfl"
    sources = {report_dir: ".txt", source_dir: ".py"}
    zip_dir = current_dir / "reports"
    make_zip(zip_dir, file_name, sources)
