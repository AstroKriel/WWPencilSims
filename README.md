# WWPencilSims (working with Pencil simulations)

`ww_pencil_sims` loads [Pencil Code](https://github.com/pencil-code/pencil-code) snapshots into [jormi](https://github.com/AstroKriel/PythonHelpers) field types. It reads both HDF5 and Fortran-binary output, and picks the right reader for each run.

## Getting set up

`ww_pencil_sims` installs `jormi` from the folder next to it, so it is meant to be used as a submodule within [Asgard](https://github.com/AstroKriel/Asgard).

```bash
cd Asgard/sindri/submodules/ww-pencil-sims
uv sync
```

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
