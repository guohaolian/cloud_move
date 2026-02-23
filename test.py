import xarray as xr

ds = xr.open_dataset("data/CHGT/AHI-CHGT_v1r0_h08_s202210071210199_e202210071210533_c202210071228011.nc")
for name, var in ds.data_vars.items():
    print(f"{name:30s} {var.dims} {var.dtype}")
# print(ds)

# import xarray as xr
# import numpy as np
#
# ds = xr.open_dataset("data/AHI-CMSK_v1r0_h08_s202210071200199_e202210071200533_c202210071218023.nc")
# v = ds["CloudMaskBinary"].values
# print(np.unique(v[::50, ::50]))  # 抽样看取值


