"""Entry point of the packaged app (PyInstaller)."""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()  # joblib / dask workers in a frozen app
    from app.gui import main

    main()
