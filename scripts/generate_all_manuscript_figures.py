#!/usr/bin/env python3
"""Master orchestrator for generating ALL manuscript figures.

This script coordinates the execution of all figure-generating scripts in the
proper order, ensuring comprehensive logging and error handling. It serves as
the single entry point for figure generation called by render_pdf.sh.

Figure Generation Pipeline:
1. Basic research figures (convergence plots, experimental setup)
2. Evolutionary simulation figures (FEP evolution dynamics)
3. Classical evolutionary analysis figures (kin selection, Price equation, etc.)
4. Comprehensive visualization suite (all domains)

All outputs are logged and validated for completeness.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path


def _ensure_src_on_path() -> None:
    """Ensure src/ is on Python path for imports."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    src_path = os.path.join(repo_root, "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def get_output_dirs() -> dict[str, str]:
    """Get all output directory paths."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    # Try to get paths from the paths module first
    try:
        from paths import get_data_dir, get_figure_dir, get_output_dir

        return {
            "output": get_output_dir(),
            "figures": get_figure_dir(),
            "data": get_data_dir(),
        }
    except ImportError:
        # Fallback to default paths
        output_dir = os.path.join(repo_root, "output")
        return {
            "output": output_dir,
            "figures": os.path.join(output_dir, "figures"),
            "data": os.path.join(output_dir, "data"),
        }


def run_script_with_logging(
    script_name: str, description: str
) -> tuple[bool, list[str]]:
    """Run a script with comprehensive logging and error capture."""
    print(f"🔄 Running {script_name}: {description}")

    script_path = os.path.join(os.path.dirname(__file__), script_name)

    if not os.path.exists(script_path):
        error_msg = f"Script not found: {script_path}"
        print(f"❌ {error_msg}")
        return False, [error_msg]

    try:
        # First attempt: import the script as a module and call its main()
        module_name = os.path.splitext(script_name)[0]
        scripts_dir = os.path.dirname(__file__)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)

        try:
            mod = __import__(module_name)
            if hasattr(mod, "main"):
                import contextlib
                import io

                buf = io.StringIO()
                start_time = time.time()
                with contextlib.redirect_stdout(buf):
                    try:
                        mod.main()
                    except TypeError:
                        # Some scripts expect no args; call without parameters
                        mod.main()
                end_time = time.time()
                out = buf.getvalue()
                print(f"   Duration: {end_time - start_time:.2f}s")
                if out:
                    print("   📤 STDOUT:")
                    for line in out.strip().split("\n"):
                        if line.strip():
                            print(f"     {line}")
                print(f"✅ Successfully completed {script_name} (imported)")
                return True, out.strip().split("\n")
        except Exception:  # noqa: BLE001, S110 - fall back to a subprocess
            # Fall back to subprocess if import/call fails
            pass

        # Fallback: run the script as a subprocess
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        start_time = time.time()
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            env=env,
            cwd=os.path.dirname(__file__),
            check=False,
        )
        end_time = time.time()

        # Log the output
        print(f"   Duration: {end_time - start_time:.2f}s")
        print(f"   Exit code: {result.returncode}")

        if result.stdout:
            print("   📤 STDOUT:")
            for line in result.stdout.strip().split("\n"):
                if line.strip():
                    print(f"     {line}")

        if result.stderr:
            print("   ⚠️  STDERR:")
            for line in result.stderr.strip().split("\n"):
                if line.strip():
                    print(f"     {line}")

        success = result.returncode == 0
        if success:
            print(f"✅ Successfully completed {script_name} (subprocess)")
        else:
            print(f"❌ Failed {script_name}")

        return success, result.stdout.strip().split("\n") + result.stderr.strip().split(
            "\n"
        )

    except Exception as e:  # noqa: BLE001 - report and continue
        error_msg = f"Exception running {script_name}: {e!s}"
        print(f"❌ {error_msg}")
        return False, [error_msg]


def validate_outputs(output_dirs: dict[str, str]) -> dict[str, list[str]]:
    """Validate that all expected outputs were generated."""
    validation_results = {"figures": [], "data": [], "missing": [], "errors": []}

    # Check figures directory
    figures_dir = Path(output_dirs["figures"])
    if figures_dir.exists():
        figure_files = list(figures_dir.glob("*.png"))
        validation_results["figures"] = [f.name for f in figure_files]
        print(f"📊 Found {len(figure_files)} figure files")
        for fig in sorted(figure_files):
            print(f"   ✅ {fig.name}")
    else:
        validation_results["errors"].append(
            f"Figures directory not found: {figures_dir}"
        )

    # Check data directory
    data_dir = Path(output_dirs["data"])
    if data_dir.exists():
        data_files = (
            list(data_dir.glob("*.json"))
            + list(data_dir.glob("*.npz"))
            + list(data_dir.glob("*.csv"))
        )
        validation_results["data"] = [f.name for f in data_files]
        print(f"💾 Found {len(data_files)} data files")
        for data in sorted(data_files):
            print(f"   ✅ {data.name}")
    else:
        validation_results["errors"].append(f"Data directory not found: {data_dir}")

    # Check for critical missing files
    critical_figures = [
        "convergence_plot.png",
        "experimental_setup.png",
        "fep_evolution_simulation.png",
        "comprehensive_kin_selection_analysis.png",
        "comprehensive_price_equation_analysis.png",
        "comprehensive_lande_arnold_analysis.png",
        "classical_kin_selection_analysis.png",
        "classical_price_equation_analysis.png",
        "classical_lande_arnold_analysis.png",
        "classical_nucleotide_models_analysis.png",
        "classical_advanced_algorithms_analysis.png",
    ]

    for critical_fig in critical_figures:
        fig_path = figures_dir / critical_fig
        if not fig_path.exists():
            validation_results["missing"].append(critical_fig)

    return validation_results


def main() -> None:
    """Generate ALL manuscript figures with comprehensive orchestration."""
    print("🎯 MASTER FIGURE GENERATION ORCHESTRATOR")
    print("=" * 60)
    print("This script coordinates all figure generation for the manuscript.")
    print("All scripts will be executed in the proper order with full logging.")
    print()

    # Set matplotlib backend for headless operation
    os.environ.setdefault("MPLBACKEND", "Agg")
    _ensure_src_on_path()

    # Get output directories
    output_dirs = get_output_dirs()
    print("📁 Output directories:")
    for name, path in output_dirs.items():
        print(f"   {name}: {path}")
    print()

    # Define the figure generation pipeline
    # Ensure basic research figures are generated first so validation doesn't
    # incorrectly mark them as missing before other scripts run.
    pipeline = [
        (
            "generate_research_figures.py",
            "Research figures (convergence, experimental setup)",
        ),
        # Evolutionary simulation
        ("evolutionary_simulation.py", "FEP evolution simulation figures"),
        # Classical evolutionary analysis
        ("kin_selection_demonstrator.py", "Kin selection analysis and Hamilton's rule"),
        ("price_equation_demonstrator.py", "Price equation decomposition analysis"),
        ("lande_arnold_demonstrator.py", "Lande-Arnold quantitative genetics analysis"),
        # Comprehensive visualization suite (last, as it depends on others)
        (
            "visualization_demonstrator.py",
            "Comprehensive visualization suite for all domains",
        ),
        # Classical evolutionary algorithms demo (summary)
        (
            "classical_evolutionary_algorithms.py",
            "Classical evolutionary algorithms demonstration",
        ),
    ]

    # Execute the pipeline
    results = []
    failed_scripts = []

    print("🚀 Starting figure generation pipeline...")
    print()

    for i, (script_name, description) in enumerate(pipeline, 1):
        print(f"[{i:2d}/{len(pipeline)}] {'=' * 50}")

        success, output_lines = run_script_with_logging(script_name, description)
        results.append((script_name, success, output_lines))

        if not success:
            failed_scripts.append(script_name)
            print("⚠️  Continuing with next script despite failure...")
        print()

    # Validate outputs
    print("🔍 VALIDATING GENERATED OUTPUTS")
    print("=" * 40)
    validation = validate_outputs(output_dirs)

    # Summary
    print("\n📋 GENERATION SUMMARY")
    print("=" * 30)

    successful = sum(1 for _, success, _ in results if success)
    total = len(results)

    print(f"Scripts executed: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed_scripts)}")

    if failed_scripts:
        print("❌ Failed scripts:")
        for script in failed_scripts:
            print(f"   - {script}")
    else:
        print("✅ All scripts completed successfully!")

    print(f"\n📊 Figures generated: {len(validation['figures'])}")
    print(f"💾 Data files created: {len(validation['data'])}")

    if validation["missing"]:
        print("⚠️  Missing critical figures:")
        for missing in validation["missing"]:
            print(f"   - {missing}")

    if validation["errors"]:
        print("❌ Validation errors:")
        for error in validation["errors"]:
            print(f"   - {error}")

    # Save summary report
    summary_path = os.path.join(output_dirs["data"], "figure_generation_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    summary = {
        "execution_time": time.time(),
        "total_scripts": total,
        "successful_scripts": successful,
        "failed_scripts": failed_scripts,
        "figures_generated": validation["figures"],
        "data_files_created": validation["data"],
        "missing_critical_figures": validation["missing"],
        "validation_errors": validation["errors"],
        "script_results": [
            {
                "script": script_name,
                "success": success,
                "output_lines": len(output_lines),
            }
            for script_name, success, output_lines in results
        ],
    }

    import json

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n📄 Summary report saved to: {summary_path}")

    # Final status
    if (
        len(failed_scripts) == 0
        and len(validation["missing"]) == 0
        and len(validation["errors"]) == 0
    ):
        print("\n🎉 ALL FIGURES GENERATED SUCCESSFULLY!")
        print("✅ Manuscript is ready for PDF generation.")
    else:
        print("\n⚠️  Some issues detected during figure generation.")
        print("Check the summary report for details.")
        sys.exit(1)

    # Print paths for render system
    print(summary_path)
    for figure in validation["figures"]:
        print(os.path.join(output_dirs["figures"], figure))


if __name__ == "__main__":
    main()
