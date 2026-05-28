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
## === BINARY BACKEND
##


class BinaryBackend:
    """Pencil distributed/collated Fortran-binary backend.

    Reads the classic Pencil output (`data/proc<N>/VAR*` per rank, or a collated
    `data/allprocs/var.dat`). Not yet implemented; this placeholder keeps the backend
    seam in place so the reader can be filled in without touching `PencilSnapshot`.
    """

    snapshot_path: Path
    sim_dir: Path

    def __init__(
        self,
        *,
        snapshot_path: str | Path,
        sim_dir: str | Path,
    ) -> None:
        """Store the snapshot path and the run directory."""
        self.snapshot_path = Path(snapshot_path)
        self.sim_dir = Path(sim_dir)

    def list_field_names(
        self,
    ) -> list[str]:
        raise NotImplementedError("BinaryBackend: Fortran-binary reader not yet implemented.")

    def read_sim_time(
        self,
    ) -> float:
        raise NotImplementedError("BinaryBackend: Fortran-binary reader not yet implemented.")

    def read_domain(
        self,
    ) -> _backend_protocol.RawDomain:
        raise NotImplementedError("BinaryBackend: Fortran-binary reader not yet implemented.")

    def read_3d_sarray(
        self,
        *,
        field_name: str,
    ) -> NDArray[numpy.float64]:
        raise NotImplementedError("BinaryBackend: Fortran-binary reader not yet implemented.")


## } MODULE
