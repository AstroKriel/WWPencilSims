## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

from numpy.typing import NDArray

## local
from . import _backend_protocol

##
## === HDF5 BACKEND
##


class Hdf5Backend:
    """Pencil HDF5 backend.

    Reads a single `allprocs/VAR*.h5` snapshot plus the run-level `grid.h5` and
    `param.nml`. The reading logic is built up against real data under
    `kriel-schober-ssd-saturation/datasets/dev/`; for now the methods declare the
    interface and raise until implemented.
    """

    snapshot_path: Path
    sim_dir: Path

    def __init__(
        self,
        *,
        snapshot_path: str | Path,
        sim_dir: str | Path,
    ) -> None:
        """Store the snapshot file path and the run directory (holds `grid.h5`, `param.nml`)."""
        self.snapshot_path = Path(snapshot_path)
        self.sim_dir = Path(sim_dir)

    def list_field_names(
        self,
    ) -> list[str]:
        raise NotImplementedError(
            "Hdf5Backend.list_field_names: read the field group from VAR*.h5;"
            " build against datasets/dev.",
        )

    def read_sim_time(
        self,
    ) -> float:
        raise NotImplementedError(
            "Hdf5Backend.read_sim_time: read `t` from VAR*.h5; build against datasets/dev.",
        )

    def read_domain(
        self,
    ) -> _backend_protocol.RawDomain:
        raise NotImplementedError(
            "Hdf5Backend.read_domain: read resolution and bounds from grid.h5;"
            " build against datasets/dev.",
        )

    def read_3d_sarray(
        self,
        *,
        field_name: str,
    ) -> NDArray[numpy.float64]:
        raise NotImplementedError(
            f"Hdf5Backend.read_3d_sarray({field_name!r}): read the field dataset from VAR*.h5;"
            " build against datasets/dev.",
        )


## } MODULE
