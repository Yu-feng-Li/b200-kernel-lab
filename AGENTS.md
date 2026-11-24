# B200 Kernel Lab

Keep CUDA and CUDA-dependent imports in the remote worker, kernel and baseline modules. Keep report parsing, metric calculation and dashboard rendering on the client. Store benchmark measurements and profiler output under a unique run ID, with the source used for that run.

Validate each implementation against a reference before timing. Keep logical shape, physical padding, backend and dtype explicit. Preserve unsupported baseline reasons, report source files and missing counter values.

For implementation work use the `modal` Conda environment. Run `python run.py --help` and check the relevant B200 workflow. Keep benchmark and profiler artifacts under the ignored `artifacts/` directory.
