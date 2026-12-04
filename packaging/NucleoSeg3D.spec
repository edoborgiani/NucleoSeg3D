# PyInstaller spec of the NucleoSeg3D desktop app.
#
# Build from the repository root (in an environment with
# install/requirements-app.txt and pyinstaller installed):
#
#     pyinstaller packaging/NucleoSeg3D.spec --noconfirm
#
# Output: dist/NucleoSeg3D/ (Windows, Linux) or dist/NucleoSeg3D.app (macOS).

import os
import sys

from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
NAME = "NucleoSeg3D"

datas, binaries, hiddenimports = [], [], []

# Packages that load data files, plugins, readers or submodules dynamically:
# bundle them whole.
for package in (
    # napari and its ecosystem (icons, shaders, plugin manifests)
    "napari", "napari_builtins", "napari_resources", "napari_svg", "vispy",
    "magicgui", "superqt", "app_model", "npe2", "in_n_out", "psygnal",
    "pydantic_extra_types", "pint", "pyconify",
    # image readers (aicsimageio picks its readers by import at run time)
    "aicsimageio", "ome_types", "xsdata", "xsdata_pydantic_basemodel",
    "nd2", "nd2reader", "readlif", "aicspylibczi",
    "oiffile", "tifffile", "imagecodecs", "dask",
    # meshing / reports
    "pyvista", "meshlib", "tetgen", "meshio", "reportlab", "xlsxwriter",
):
    try:
        package_datas, package_binaries, package_hidden = collect_all(package)
    except Exception as error:  # an optional package that is not installed
        print(f"[spec] skipping {package}: {error}")
        continue
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

# Entry points / version checks read the distribution metadata.
for distribution in ("napari", "aicsimageio", "ome-types", "dask", "tifffile", "imageio",
                     "pyvista", "meshio", "scikit-image", "numpy"):
    try:
        datas += copy_metadata(distribution, recursive=distribution == "napari")
    except Exception as error:
        print(f"[spec] no metadata for {distribution}: {error}")

# xsdata (used by ome_types, used by aicsimageio) loads its plugins from entry
# points at import time: bundle every module registered there, or the app
# fails with "No module named 'xsdata_pydantic_basemodel.hooks'".
from importlib.metadata import entry_points

for entry_point in entry_points():
    if entry_point.group.startswith("xsdata"):
        hiddenimports.append(entry_point.module)
        if entry_point.dist is not None:
            try:
                datas += copy_metadata(entry_point.dist.name)
            except Exception as error:
                print(f"[spec] no metadata for {entry_point.dist.name}: {error}")

# The validated segmentation settings: helpers/optimal_settings.py reads
# them from <bundle>/settings/.
datas += [(os.path.join(ROOT, "settings", "*.json"), "settings")]

# The repository and commit of the build (written by the build workflow), for
# the update check of app/updates.py. A local build without it is not checked.
build_info = os.path.join(ROOT, "app", "_build_info.json")
if os.path.exists(build_info):
    datas += [(build_info, "app")]

hiddenimports += [
    "app.gui",
    "app.pipeline",
    "app.updates",
    "helpers.notebook_helpers",
    "helpers.notebook_setup_helpers",
    "helpers.optimal_settings",
    "helpers.optimal_settings_ld",
    "helpers.histogram_adapt",
    "helpers.depth_window",
    "helpers.nuclei_side",
    "SimpleITK",
    "cv2",
]

# Not used by the app; the notebook stack, the deep-learning methods and other
# Qt bindings would only add size (and two Qt bindings make PyInstaller fail).
excludes = [
    "PyQt5", "PySide2", "PySide6", "tkinter",
    "IPython.kernel", "ipykernel", "jupyter", "jupyterlab", "notebook", "jupyter_server",
    "nbconvert", "nbformat", "napari_console", "qtconsole",
    "pytest",
    "tensorflow", "keras", "csbdeep", "stardist", "torch", "cellpose",
]

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    upx=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{NAME}.app",
        bundle_identifier="io.github.edoborgiani.nucleoseg3d",
        info_plist={
            "NSHighResolutionCapable": True,
            "CFBundleShortVersionString": os.environ.get("APP_VERSION", "1.6.41").lstrip("v"),
        },
    )
