# PyInstaller spec: one folder, two programs sharing the same libraries (design note 6.2).
#
#   QuantResearchLab.exe  windowed desktop app (qrlab_app), also `--self-test WORKSPACE`
#   qrlab.exe             console command line (qrlab.cli)
#
# Build from the repository root, in the locked environment:
#   uv sync --locked --extra app --extra parquet --group build
#   uv run pyinstaller --noconfirm --clean packaging/qrlab.spec
# The folder appears in dist/Quant Research Lab/. build-info.json and the notices are added
# next to the programs afterwards (see packaging/README.md).

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821 - SPECPATH is defined by PyInstaller

# The runner records these versions through importlib.metadata (experiments.runner): without
# their metadata a frozen run would fail.
METADATA = ["quant-research-lab", "numpy", "pandas", "scipy", "statsmodels", "matplotlib"]
datas = [item for name in METADATA for item in copy_metadata(name)]
# SciPy's table of Sobol direction numbers. PyInstaller's own hooks miss it, and without it
# SciPy only prints a warning and returns points that are all zero.
datas += collect_data_files("scipy.stats", includes=["_sobol_direction_numbers.npz"])
# The window's icon (design note 12.4), next to the app's modules as in the source tree.
datas.append((str(ROOT / "src" / "qrlab_app" / "resources" / "qrlab.png"), "qrlab_app/resources"))
# The Tabler outline icons and their MIT licence (design note 14.6b, step R1).
datas.append(
    (str(ROOT / "src" / "qrlab_app" / "resources" / "icons"), "qrlab_app/resources/icons")
)
# The layouts of the issuers' holdings files, read by qrlab.instruments.layouts (note 20.6).
datas.append(
    (str(ROOT / "src" / "qrlab" / "instruments" / "issuer_files"), "qrlab/instruments/issuer_files")
)
# The layouts of the price files, read by qrlab.data.price_layouts (design note 22.20).
datas.append((str(ROOT / "src" / "qrlab" / "data" / "price_files"), "qrlab/data/price_files"))
# The examples, in the repository's layout under examples/ (design note 14.6b, step R5): Home's
# "Open the examples" makes a workspace from them (qrlab_app.examples). All synthetic.
for config in sorted((ROOT / "configs" / "experiments").glob("example_*.toml")):
    datas.append((str(config), "examples/configs/experiments"))
# The studies, for the catalogue of analyses (design note 22.18): "studies" next to them.
for folder in ("checks", "csv_mappings", "scenarios", "studies"):
    datas.append((str(ROOT / "configs" / folder), f"examples/configs/{folder}"))
datas.append((str(ROOT / "examples" / "data"), "examples/examples/data"))
datas.append((str(ROOT / "examples" / "lab"), "examples/examples/lab"))
# The methodology pages, opened from the help on every screen (design note 14.6b, step R11).
for page in sorted((ROOT / "docs" / "methodology").glob("*.md")):
    if page.name != "index.md":
        datas.append((str(page), "methodology"))
ICON = str(ROOT / "packaging" / "qrlab.ico")

# Never needed at run time; leaving them out keeps the bundle smaller.
EXCLUDES = [
    "tkinter",
    "_tkinter",
    "IPython",
    "jupyter_client",
    "notebook",
    "pytest",
    "sklearn",  # only used by tests, as an independent cross-check
    "matplotlib.backends.backend_tkagg",
]


def analysis(script: str) -> Analysis:  # noqa: F821 - Analysis is defined by PyInstaller
    return Analysis(  # noqa: F821
        [str(ROOT / "packaging" / script)],
        pathex=[str(ROOT / "src")],
        datas=datas,
        excludes=EXCLUDES,
        noarchive=False,
    )


gui = analysis("launch_app.py")
cli = analysis("launch_cli.py")

gui_exe = EXE(  # noqa: F821
    PYZ(gui.pure),  # noqa: F821
    gui.scripts,
    [],
    exclude_binaries=True,
    name="QuantResearchLab",
    icon=ICON,
    console=False,
    upx=False,
)
cli_exe = EXE(  # noqa: F821
    PYZ(cli.pure),  # noqa: F821
    cli.scripts,
    [],
    exclude_binaries=True,
    name="qrlab",
    icon=ICON,
    console=True,
    upx=False,
)
COLLECT(  # noqa: F821
    gui_exe,
    gui.binaries,
    gui.datas,
    cli_exe,
    cli.binaries,
    cli.datas,
    upx=False,
    name="Quant Research Lab",
)
