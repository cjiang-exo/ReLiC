"""Read-only, on-demand LBL tables for the pRT 3.3.3 transmission path."""
from dataclasses import dataclass

import h5py
import numpy as np
from petitRADTRANS import physical_constants as cst
from petitRADTRANS.fortran_inputs import fortran_inputs as finput
from petitRADTRANS.radtrans import Radtrans


@dataclass
class MappedTable:
    path: str
    offset: int
    shape: tuple
    spectral_slice: slice
    inverse_mass: float
    coverage: tuple | None = None

    @classmethod
    def inspect(cls, path, frequencies, nt, npres):
        with h5py.File(path, "r") as f:
            data = f["xsecarr"]
            offset = data.id.get_offset()
            if (offset is None or data.dtype != np.float64 or data.external
                    or data.shape != (npres, nt, f["bin_edges"].size)):
                raise ValueError(f"Expected contiguous native float64 LBL table in {path}")
            nu = f["bin_edges"][:] * cst.c
            start = nu.searchsorted(frequencies.min() * (1 - 1e-12))
            stop = nu.searchsorted(frequencies.max() * (1 + 1e-12), side="right")
            file_grid = nu[start:stop][::-1]
            coverage = None
            if file_grid.size != frequencies.size:
                # pRT extends the model grid with zero line opacity beyond the file.
                dest, src = Radtrans._Radtrans__get_frequency_grids_intersection_indices(
                    frequencies, file_grid)
                coverage = dest, src
                file_grid = file_grid[src]
                frequencies = frequencies[dest]
            if not file_grid.size or not np.allclose(
                    file_grid, frequencies, rtol=1e-12, atol=0):
                raise ValueError(f"Misaligned LBL grid in {path}. Check the spectral coverage and sampling.")
            mass = f["mol_mass"][()].item()
            return cls(path, offset, data.shape, slice(start, stop), 1 / (mass * cst.amu), coverage)

    def read(self, temperatures):
        # Map only for this conversion. Dropping the mapping releases resident
        # pages without evicting the OS file cache or modifying the input file.
        data = np.memmap(self.path, mode="r", offset=self.offset,
                         dtype=np.float64, shape=self.shape)
        view = data[:, temperatures, self.spectral_slice].transpose(1, 0, 2)
        # pRT flattens the grid in T-major, P-minor order. Fuse reversal,
        # conversion to opacity and packing into a single allocation.
        packed = np.multiply(view[..., ::-1], self.inverse_mass, order="C")
        if self.coverage is not None:
            dest, src = self.coverage
            padded = np.zeros((*packed.shape[:2], dest.size))
            padded[..., dest] = packed[..., src]
            packed = padded
        return packed.reshape(-1, packed.shape[-1]).T[None, :, :]


class MappedRadtrans(Radtrans):
    def load_line_opacities(self, path_input_data):
        if self._line_opacity_mode != "lbl" or self._line_by_line_opacity_sampling != 1:
            raise ValueError("Mapped opacity requires LBL sampling 1")
        tables = self._lines_loaded_opacities
        for species in self._line_species:
            path = self._Radtrans__get_line_opacity_file(
                path_input_data, species, "line_by_line_opacities")
            pt, nt, npres = self.load_line_opacities_pressure_temperature_grid(path)
            if nt < 2 or not np.all(np.diff(pt[::npres, 0]) > 0):
                raise ValueError(f"Invalid temperature grid in {path}")
            tables["temperature_pressure_grid"][species] = pt
            tables["temperature_grid_size"][species] = nt
            tables["pressure_grid_size"][species] = npres
            tables["opacity_grid"][species] = MappedTable.inspect(
                path, self._frequencies, nt, npres)

    @staticmethod
    def _interpolate_species_opacities(
        pressures, temperatures, n_g, n_frequencies, line_opacities_grid,
        line_opacities_temperature_pressure_grid, line_opacities_temperature_grid_size,
        line_opacities_pressure_grid_size
    ):
        output = np.empty((n_g, n_frequencies, len(line_opacities_grid), pressures.size),
                          dtype=np.float64, order="F")
        for i, (species, table) in enumerate(line_opacities_grid.items()):
            npres = line_opacities_pressure_grid_size[species]
            pt = line_opacities_temperature_pressure_grid[species]
            grid = pt[::npres, 0]
            # Retain both bracketing temperatures even outside the tabulated range.
            lo, hi = np.clip(grid.searchsorted([np.min(temperatures), np.max(temperatures)]),
                             1, grid.size - 1)
            start, stop = lo - 1, hi + 1
            output[:, :, i, :] = finput.interpolate_line_opacities(
                pressures, temperatures, pt[start*npres:stop*npres], True,
                stop - start, npres, table.read(slice(start, stop)))
        return output
