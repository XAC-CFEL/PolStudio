import multiprocessing

# Guard: worker processes (spawn) re-import this module and must not start the GUI
if __name__ == "__main__":
    # In the standalone build the worker processes are PolStudio.exe itself; this hands them to multiprocessing
    multiprocessing.freeze_support()
    from polstudio.app import main
    main()
