## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
)
from jormi.ww_types import bounds_types
from jormi.ww_validation import validate_types

## local
from . import find_snapshots
from ._backends import _backend_protocol

##
## === SNAPSHOT OPERATOR CLASS
##


class PencilSnapshot:
    """Backend-agnostic interface for loading Pencil-code snapshots.

    Holds a backend (HDF5 or Fortran-binary) and exposes the high-level field API.
    Raw reads are delegated to the backend; all jormi field-model wrapping lives here.
    """

    snapshot_path: Path
    sim_dir: Path
    verbose: bool
    _backend: _backend_protocol.SnapshotBackend
    _sim_time: float | None
    _uniform_grid_domain_3d: domain_models.UniformGridDomain_3D | None

    def __init__(
        self,
        *,
        snapshot_path: str | Path,
        sim_dir: str | Path | None = None,
        backend: _backend_protocol.SnapshotBackend | None = None,
        verbose: bool = True,
    ) -> None:
        """Initialise a snapshot handle; auto-detect the backend unless one is supplied.

        `sim_dir` defaults to the snapshot's grandparent (`allprocs/VAR*.h5` -> run dir).
        """
        validate_types.ensure_bool(
            param=verbose,
            param_name="verbose",
        )
        self.snapshot_path = Path(snapshot_path)
        self.sim_dir = Path(sim_dir) if sim_dir is not None else self.snapshot_path.parent.parent
        self.verbose = verbose
        if backend is not None:
            self._backend = backend
        else:
            self._backend = find_snapshots.resolve_backend(
                snapshot_path=self.snapshot_path,
                sim_dir=self.sim_dir,
            )
        self._sim_time = None
        self._uniform_grid_domain_3d = None

    ##
    ## --- PROBE SNAPSHOT
    ##

    @property
    def sim_time(
        self,
    ) -> float:
        """Simulation time in code units; cached after first read."""
        if self._sim_time is None:
            self._sim_time = self._backend.read_sim_time()
        return self._sim_time

    def list_available_field_names(
        self,
    ) -> list[str]:
        """List the raw scalar field names available in this snapshot."""
        return self._backend.list_field_names()

    ##
    ## --- DOMAIN
    ##

    def load_3d_uniform_domain(
        self,
    ) -> domain_models.UniformGridDomain_3D:
        """Return uniform domain metadata: bounds, resolution, periodicity; cached after first read."""
        if self._uniform_grid_domain_3d is not None:
            return self._uniform_grid_domain_3d
        raw_domain = self._backend.read_domain()
        uniform_grid_domain_3d = domain_models.UniformGridDomain_3D(
            periodicity=raw_domain.periodicity,
            resolution=raw_domain.resolution,
            domain_bounds=(
                bounds_types.StrictlyIncreasingBounds(*raw_domain.domain_bounds[0]),
                bounds_types.StrictlyIncreasingBounds(*raw_domain.domain_bounds[1]),
                bounds_types.StrictlyIncreasingBounds(*raw_domain.domain_bounds[2]),
            ),
        )
        self._uniform_grid_domain_3d = uniform_grid_domain_3d
        return uniform_grid_domain_3d

    ##
    ## --- CORE FIELD LOADERS
    ##

    def load_3d_sfield(
        self,
        *,
        field_name: str,
        latex_label: str,
    ) -> field_models.ScalarField_3D:
        """Load a named scalar field and wrap it as a `ScalarField_3D`."""
        validate_types.ensure_nonempty_string(
            param=field_name,
            param_name="field_name",
        )
        validate_types.ensure_nonempty_string(
            param=latex_label,
            param_name="latex_label",
        )
        sarray_3d = self._backend.read_3d_sarray(field_name=field_name)
        uniform_grid_domain_3d = self.load_3d_uniform_domain()
        return field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=sarray_3d,
            uniform_grid_domain_3d=uniform_grid_domain_3d,
            field_name=field_name,
            latex_label=latex_label,
            sim_time=self.sim_time,
        )

    def load_3d_vfield(
        self,
        *,
        component_field_names: dict[cartesian_axes.CartesianAxis_3D, str],
        field_name: str,
        latex_label: str,
    ) -> field_models.VectorField_3D:
        """Load three named scalar components and stack them into a `VectorField_3D`."""
        if set(component_field_names) != set(cartesian_axes.DEFAULT_3D_AXES_ORDER):
            expected_axes = [axis.value for axis in cartesian_axes.DEFAULT_3D_AXES_ORDER]
            raise KeyError(f"`component_field_names` must contain all 3 components {expected_axes}.")
        validate_types.ensure_nonempty_string(
            param=field_name,
            param_name="field_name",
        )
        validate_types.ensure_nonempty_string(
            param=latex_label,
            param_name="latex_label",
        )
        grouped_sarrays = {
            comp_axis: self._backend.read_3d_sarray(field_name=component_field_names[comp_axis])
            for comp_axis in cartesian_axes.DEFAULT_3D_AXES_ORDER
        }
        varray_3d = numpy.stack(
            [grouped_sarrays[comp_axis] for comp_axis in cartesian_axes.DEFAULT_3D_AXES_ORDER],
            axis=0,
        )
        uniform_grid_domain_3d = self.load_3d_uniform_domain()
        return field_models.VectorField_3D.from_3d_varray(
            varray_3d=varray_3d,
            uniform_grid_domain_3d=uniform_grid_domain_3d,
            sim_time=self.sim_time,
            field_name=field_name,
            latex_label=latex_label,
        )

    ##
    ## --- NAMED FIELDS
    ##

    ## TODO: add convenience loaders (density, velocity, magnetic) once the Pencil field
    ## naming is confirmed against datasets/dev (e.g. `lnrho` vs `rho`, `uu`/`ux,uy,uz`,
    ## magnetic vector potential `aa` vs field `bb`).


## } MODULE
