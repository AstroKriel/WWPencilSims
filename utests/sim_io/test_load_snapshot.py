## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import typing
import unittest

## third-party
import numpy
from numpy.typing import NDArray

## personal
from jormi.ww_fields import cartesian_axes
from jormi.ww_fields.uniform_grid.fields_3d import field_models

## local
from ww_pencil_sims.sim_io import load_snapshot
from ww_pencil_sims.sim_io._backends import _backend_protocol

##
## === HELPERS
##

_RESOLUTION = (2, 3, 4)
_DOMAIN_BOUNDS = ((0.0, 1.0), (0.0, 2.0), (-1.0, 1.0))
_PERIODICITY = (True, True, False)
_SIM_TIME = 1.5
_FIELD_VALUES = {"rho": 1.0, "ux": 2.0, "uy": 3.0, "uz": 4.0}


@typing.final
class _StubBackend:
    """Stands in for the HDF5 and binary readers; every field is uniform."""

    def list_field_names(
        self,
    ) -> list[str]:
        return list(_FIELD_VALUES)

    def read_sim_time(
        self,
    ) -> float:
        return _SIM_TIME

    def read_domain(
        self,
    ) -> _backend_protocol.RawDomain:
        return _backend_protocol.RawDomain(
            resolution=_RESOLUTION,
            domain_bounds=_DOMAIN_BOUNDS,
            periodicity=_PERIODICITY,
        )

    def read_3d_sarray(
        self,
        *,
        field_name: str,
    ) -> NDArray[numpy.float64]:
        return numpy.full(_RESOLUTION, _FIELD_VALUES[field_name])


def _make_snapshot() -> load_snapshot.PencilSnapshot:
    return load_snapshot.PencilSnapshot(
        snapshot_path="/unused/allprocs/VAR1.h5",
        backend=_StubBackend(),
        verbose=False,
    )


##
## === TEST SUITE
##


class TestPencilSnapshot_Loaders(unittest.TestCase):

    def test_domain_keeps_what_the_backend_read(
        self,
    ):
        domain = _make_snapshot().load_3d_uniform_domain()
        bounds = tuple((_bounds.lower, _bounds.upper) for _bounds in domain.domain_bounds)
        self.assertEqual(domain.resolution, _RESOLUTION)
        self.assertEqual(domain.periodicity, _PERIODICITY)
        self.assertEqual(bounds, _DOMAIN_BOUNDS)

    def test_scalar_field(
        self,
    ):
        sfield_3d = _make_snapshot().load_3d_sfield(
            field_name="rho",
            latex_label=r"\rho",
        )
        numpy.testing.assert_array_equal(
            field_models.extract_3d_sarray(sfield_3d),
            numpy.full(_RESOLUTION, _FIELD_VALUES["rho"]),
        )
        self.assertEqual(sfield_3d.sim_time, _SIM_TIME)

    def test_vector_field_components_are_in_axis_order(
        self,
    ):
        component_names: dict[cartesian_axes.CartesianAxis_3D, str] = dict(zip(cartesian_axes.DEFAULT_3D_AXES_ORDER, ("ux", "uy", "uz"), strict=True))
        vfield_3d = _make_snapshot().load_3d_vfield(
            component_field_names=component_names,
            field_name="velocity",
            latex_label=r"\vec{v}",
        )
        varray_3d = field_models.extract_3d_varray(vfield_3d)
        self.assertEqual(varray_3d.shape, (3, *_RESOLUTION))
        self.assertEqual([float(_sarray.mean()) for _sarray in varray_3d], [2.0, 3.0, 4.0])
        self.assertEqual(vfield_3d.sim_time, _SIM_TIME)


## } U-TEST
