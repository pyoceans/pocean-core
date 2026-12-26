from collections import OrderedDict
from copy import copy

import numpy as np
import pandas as pd
from cftime import date2num
from netCDF4 import default_fillvals

from pocean import logger as L  # noqa
from pocean.cf import cf_safe_name, CFDataset
from pocean.dsg.profile import profile_calculated_metadata
from pocean.utils import (
    dict_update,
    generic_masked,
    get_default_axes,
    get_dtype,
    get_mapped_axes_variables,
    get_masked_datetime_array,
    get_ncdata_from_series,
    nativize_times,
    normalize_array,
    normalize_countable_array,
)


def _profile_dtype(series):
    """Use the storage dtype for pandas categories and nullable numbers."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.cat.categories
    dtype = get_dtype(series)
    if pd.api.types.is_bool_dtype(dtype):
        return np.dtype("i1")
    return getattr(dtype, "numpy_dtype", dtype)


class OrthogonalMultidimensionalProfile(CFDataset):
    """
    If the profile instances have the same number of elements and the vertical
    coordinate values are identical for all instances, you may use the
    orthogonal multidimensional array representation. This has either a
    one-dimensional coordinate variable, z(z), provided the vertical coordinate
    values are ordered monotonically, or a one-dimensional auxiliary coordinate
    variable, alt(o), where o is the element dimension. In the former case,
    listing the vertical coordinate variable in the coordinates attributes of
    the data variables is optional.
    """

    @classmethod
    def is_mine(cls, dsg, strict=False):
        try:
            pvars = dsg.filter_by_attrs(cf_role="profile_id")
            assert len(pvars) == 1
            assert dsg.featureType.lower() == "profile"
            assert len(dsg.t_axes()) >= 1
            assert len(dsg.x_axes()) >= 1
            assert len(dsg.y_axes()) >= 1
            assert len(dsg.z_axes()) >= 1

            # Allow for string variables
            pvar = pvars[0]
            # 0 = single
            # 1 = array of strings/ints/bytes/etc
            # 2 = array of character arrays
            assert 0 <= len(pvar.dimensions) <= 2

            t = dsg.t_axes()[0]
            x = dsg.x_axes()[0]
            y = dsg.y_axes()[0]
            z = dsg.z_axes()[0]
            assert len(z.dimensions) == 1
            z_dim = dsg.dimensions[z.dimensions[0]]

            ps = normalize_array(pvar)
            is_single = False

            if pvar.ndim == 0:
                is_single = True
            elif pvar.ndim == 2:
                is_single = False
            elif isinstance(ps, str):
                # Non-dimensioned string variable
                is_single = True
            elif pvar.ndim == 1 and hasattr(ps, "dtype") and ps.dtype.kind in ["U", "S"]:
                is_single = True

            if is_single:
                assert t.size == 1
                assert x.size == 1
                assert y.size == 1
                for dv in dsg.data_vars():
                    assert len(dv.dimensions) == 1
                    assert z_dim.name in dv.dimensions
                    assert dv.size == z_dim.size
            else:
                assert t.size == pvar.size
                assert x.size == pvar.size
                assert y.size == pvar.size
                p_dim = dsg.dimensions[pvar.dimensions[0]]
                for dv in dsg.data_vars():
                    assert len(dv.dimensions) in [1, 2]  # dimensioned by profile or profile, z
                    assert z_dim.name in dv.dimensions or p_dim.name in dv.dimensions
                    assert dv.size in [z_dim.size, p_dim.size, z_dim.size * p_dim.size]

        except BaseException:
            if strict is True:
                raise
            return False

        return True

    @classmethod
    def from_dataframe(cls, df, output, **kwargs):
        """Write profiles on a common, increasing vertical axis.

        Each row identifies a profile and a level. Rows can be in any order.
        Levels missing from a profile are left as fill values. Each profile
        must have a single time and location, and at most one row per level.
        """
        axes = get_default_axes(kwargs.pop("axes", {}))
        suffix = "_dim" if kwargs.pop("unique_dims", False) else ""
        pdim, zdim = axes.profile + suffix, axes.z + suffix
        unlimited = kwargs.pop("unlimited", False)
        attributes = kwargs.pop("attributes", {})

        df = nativize_times(df.copy())
        keys = [axes.profile, axes.z]
        coords = [axes.t, axes.x, axes.y]
        if df.empty or df[keys + coords].isna().any().any():
            raise ValueError("Profiles need an identifier, level, time and location")
        if df.duplicated(keys).any():
            raise ValueError("Found duplicate levels within a profile")

        profiles = df.groupby(axes.profile, sort=False, observed=True)
        if (profiles[coords].nunique() > 1).any().any():
            raise ValueError("Each profile must have a single time and location")
        levels = pd.Index(df[axes.z].unique()).sort_values()
        columns = {c: cf_safe_name(c) for c in df if c not in keys + coords}
        names = keys + coords + ["crs"] + list(columns.values())
        if not df.columns.is_unique or len(names) != len(set(names)):
            raise ValueError("Conflicting variable names after conversion to CF names")

        with cls(output, "w") as nc:
            nc.createDimension(pdim, None if unlimited else len(profiles))
            nc.createDimension(zdim, len(levels))
            nc.createVariable("crs", "i4")
            profile = nc.createVariable(axes.profile, _profile_dtype(df[axes.profile]), (pdim,))
            time = nc.createVariable(axes.t, "f8", (pdim,))
            longitude = nc.createVariable(axes.x, _profile_dtype(df[axes.x]), (pdim,))
            latitude = nc.createVariable(axes.y, _profile_dtype(df[axes.y]), (pdim,))
            z = nc.createVariable(axes.z, _profile_dtype(df[axes.z]), (zdim,))
            z[:] = levels.to_numpy()

            attrs = dict_update(nc.nc_attributes(axes), attributes)
            variables = {}
            for column, name in columns.items():
                metadata = attrs.setdefault(name, {})
                metadata["coordinates"] = f"{axes.t} {axes.z} {axes.x} {axes.y}"
                dtype = _profile_dtype(df[column])
                if pd.api.types.is_datetime64_any_dtype(dtype):
                    dtype = np.dtype("f8")
                    metadata.setdefault("units", cls.default_time_unit)
                # Zero is a valid observation. Leave gaps at the netCDF fill value.
                default = "" if dtype is str else default_fillvals[np.dtype(dtype).str[1:]]
                fill = metadata.pop("_FillValue", default)
                variables[column] = nc.createVariable(
                    name, dtype, (pdim, zdim), fill_value=fill, zlib=True, complevel=1
                )

            nc.update_attributes(attrs)
            for i, (uid, cast) in enumerate(profiles):
                profile[i] = uid
                time[i] = date2num(
                    cast[axes.t].iloc[0], time.units, getattr(time, "calendar", "standard")
                )
                longitude[i] = cast[axes.x].iloc[0]
                latitude[i] = cast[axes.y].iloc[0]

                # Index one profile at a time instead of materializing the full grid.
                positions = levels.get_indexer(cast[axes.z])
                for column, var in variables.items():
                    present = cast[column].notna().to_numpy()
                    if not present.any():
                        continue
                    values = get_ncdata_from_series(cast[column][present], var, fillna=False)
                    if var.dtype is str:
                        row = np.full(len(levels), var._FillValue, dtype=object)
                    else:
                        row = np.ma.masked_all(len(levels), dtype=var.dtype)
                    row[positions[present]] = values
                    var[i, :] = row

        return cls(output, **kwargs)

    def nc_attributes(self, axes=None):
        axes = get_default_axes(axes)
        return dict_update(
            super().nc_attributes(),
            {
                "global": {"featureType": "profile", "cdm_data_type": "Profile"},
                axes.profile: {"cf_role": "profile_id", "long_name": "profile identifier"},
                axes.x: {"axis": "X"},
                axes.y: {"axis": "Y"},
                axes.z: {"axis": "Z"},
                axes.t: {"units": self.default_time_unit, "standard_name": "time", "axis": "T"},
            },
        )

    def calculated_metadata(
        self, df=None, geometries=True, clean_cols=True, clean_rows=True, **kwargs
    ):
        axes = get_default_axes(kwargs.pop("axes", {}))
        if df is None:
            df = self.to_dataframe(clean_cols=clean_cols, clean_rows=clean_rows, axes=axes)
        return profile_calculated_metadata(df, axes, geometries)

    def to_dataframe(self, clean_cols=True, clean_rows=True, **kwargs):
        axes = get_default_axes(kwargs.pop("axes", {}))

        axv = get_mapped_axes_variables(self, axes)

        zvar = axv.z
        zs = len(self.dimensions[zvar.dimensions[0]])

        # Profiles
        pvar = axv.profile
        p = normalize_countable_array(pvar)
        ps = p.size
        p = p.repeat(zs)

        # Z
        z = generic_masked(zvar[:], attrs=self.vatts(zvar.name))
        try:
            z = np.tile(z, ps)
        except ValueError:
            z = z.flatten()

        # T
        tvar = axv.t
        t = tvar[:].repeat(zs)
        # Keep the masked array fill value in range when cftime casts to int64.
        np.ma.set_fill_value(t, 0)
        nt = get_masked_datetime_array(t, tvar).flatten()

        # X
        xvar = axv.x
        x = generic_masked(xvar[:].repeat(zs), attrs=self.vatts(xvar.name))

        # Y
        yvar = axv.y
        y = generic_masked(yvar[:].repeat(zs), attrs=self.vatts(yvar.name))

        df_data = OrderedDict(
            [(axes.t, nt), (axes.x, x), (axes.y, y), (axes.z, z), (axes.profile, p)]
        )

        building_index_to_drop = np.ones(t.size, dtype=bool)

        # Axes variables are already processed so skip them
        extract_vars = copy(self.variables)
        for ncvar in axv._asdict().values():
            if ncvar is not None and ncvar.name in extract_vars:
                del extract_vars[ncvar.name]

        for i, (dnam, dvar) in enumerate(extract_vars.items()):
            # Profile dimension
            if dvar.dimensions == pvar.dimensions:
                vdata = generic_masked(
                    dvar[:].repeat(zs).astype(dvar.dtype), attrs=self.vatts(dnam)
                )

            # Z dimension
            elif dvar.dimensions == zvar.dimensions:
                vdata = generic_masked(
                    np.tile(dvar[:], ps).flatten().astype(dvar.dtype), attrs=self.vatts(dnam)
                )

            # Profile, z dimension
            elif dvar.dimensions == pvar.dimensions + zvar.dimensions:
                vdata = generic_masked(dvar[:].flatten().astype(dvar.dtype), attrs=self.vatts(dnam))

            else:
                vdata = generic_masked(dvar[:].flatten().astype(dvar.dtype), attrs=self.vatts(dnam))
                # Carry through size 1 variables
                if vdata.size == 1:
                    if vdata[0] is np.ma.masked:
                        L.warning(f"Skipping variable {dnam} that is completely masked")
                        continue
                else:
                    L.warning(f"Skipping variable {dnam} since it didn't match any dimension sizes")
                    continue

            # netCDF4 does not automatically mask variable-length strings.
            if dvar.dtype is str and hasattr(dvar, "_FillValue"):
                vdata = np.ma.masked_equal(vdata, dvar._FillValue)

            # Mark rows with data so we don't remove them with clear_rows
            if vdata.size == building_index_to_drop.size:
                building_index_to_drop = (building_index_to_drop == True) & (vdata.mask == True)  # noqa

            # Handle scalars here at the end
            if vdata.size == 1:
                vdata = vdata[0]

            df_data[dnam] = vdata

        df = pd.DataFrame(df_data)

        # Drop all data columns with no data
        if clean_cols:
            df = df.dropna(axis=1, how="all")

        # Drop all data rows with no data variable data
        if clean_rows:
            df = df.iloc[~building_index_to_drop]

        return df
