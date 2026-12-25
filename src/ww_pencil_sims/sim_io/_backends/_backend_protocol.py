## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Protocol

## third-party
import numpy

from numpy.typing import NDArray

##
## === RAW DOMAIN METADATA
##


@dataclass(frozen=True)
class RawDomain:
    """Raw domain metadata returned by a backend, before jormi wrapping.

    Backends return this plain struct so they stay decoupled from jormi field models;
    `PencilSnapshot` converts it into a `domain_models.UniformGridDomain_3D`.
    """

    resolution: tuple[int, int, int]
    domain_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    periodicity: tuple[bool, bool, bool]


##
## === BACKEND PROTOCOL
##


class SnapshotBackend(Protocol):
    """Raw-data interface that every Pencil I/O backend must satisfy.

    A backend deals only in raw arrays and domain metadata; all field-model wrapping
    and derived-field logic lives once in `PencilSnapshot`, independent of backend.
    """

    def list_field_names(
        self,
    ) -> list[str]:
        """Return the raw scalar field names available in the snapshot (e.g. `lnrho`, `ux`, `bx`)."""
        ...

    def read_sim_time(
        self,
    ) -> float:
        """Return the snapshot simulation time in code units."""
        ...

    def read_domain(
        self,
    ) -> RawDomain:
        """Return raw domain metadata: resolution, bounds, periodicity."""
        ...

    def read_3d_sarray(
        self,
        *,
        field_name: str,
    ) -> NDArray[numpy.float64]:
        """Return a single named scalar field as a 3D array."""
        ...


## } MODULE
