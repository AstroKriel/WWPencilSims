## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## local
from ._backends import (
    _backend_protocol,
    _binary_backend,
    _hdf5_backend,
)

##
## === BACKEND DETECTION
##


def looks_like_hdf5_sim(
    *,
    sim_dir: Path,
) -> bool:
    """Return `True` iff `sim_dir` has Pencil HDF5 output (`allprocs/VAR*.h5` or `grid.h5`)."""
    allprocs_dir = sim_dir / "allprocs"
    has_var = allprocs_dir.is_dir() and any(allprocs_dir.glob("VAR*.h5"))
    has_grid = (sim_dir / "grid.h5").is_file()
    return has_var or has_grid


def looks_like_binary_sim(
    *,
    sim_dir: Path,
) -> bool:
    """Return `True` iff `sim_dir` has classic distributed/collated binary output."""
    has_per_proc = (sim_dir / "data" / "proc0").is_dir() or (sim_dir / "proc0").is_dir()
    has_collated = (sim_dir / "data" / "allprocs" / "var.dat").is_file()
    return has_per_proc or has_collated


##
## === SNAPSHOT DISCOVERY
##


def get_snapshot_index(
    *,
    snapshot_path: Path,
) -> int:
    """Extract the integer index from a snapshot named `VAR<index>.h5` (e.g. `VAR21.h5` -> 21)."""
    digits_string = "".join(char for char in snapshot_path.stem if char.isdigit())
    if not digits_string:
        raise ValueError(f"no index digits found in snapshot name: {snapshot_path.name}.")
    return int(digits_string)


def find_hdf5_snapshots(
    *,
    sim_dir: Path,
) -> list[Path]:
    """Return `allprocs/VAR*.h5` snapshot paths under `sim_dir`, sorted by ascending index."""
    allprocs_dir = sim_dir / "allprocs"
    if not allprocs_dir.is_dir():
        return []
    snapshot_paths = list(allprocs_dir.glob("VAR*.h5"))
    snapshot_paths.sort(
        key=lambda snapshot_path: get_snapshot_index(snapshot_path=snapshot_path),
    )
    return snapshot_paths


##
## === BACKEND RESOLUTION
##


def resolve_backend(
    *,
    snapshot_path: Path,
    sim_dir: Path,
) -> _backend_protocol.SnapshotBackend:
    """Return the I/O backend matching the output format found in `sim_dir`."""
    if looks_like_hdf5_sim(sim_dir=sim_dir):
        return _hdf5_backend.Hdf5Backend(
            snapshot_path=snapshot_path,
            sim_dir=sim_dir,
        )
    if looks_like_binary_sim(sim_dir=sim_dir):
        return _binary_backend.BinaryBackend(
            snapshot_path=snapshot_path,
            sim_dir=sim_dir,
        )
    raise ValueError(f"could not detect a Pencil I/O backend; searched in {sim_dir}.")


## } MODULE
