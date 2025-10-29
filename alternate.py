import numpy as np
import scipy.io
import nemaktis as nm
# import imageio.v3 as iio
import os

# ------------------------------------------------------
# 1. Specify .mat file
# ------------------------------------------------------
mat_path = r"C:\Users\jangj\Desktop\NEMATKIS\MATLAB_SimulationResults\recent\K11=1.1e-11_Matrix\Q_matrix.mat"

# ------------------------------------------------------
# 2. Load MATLAB .mat file
# ------------------------------------------------------
data = scipy.io.loadmat(mat_path, squeeze_me=True)
print("Keys in file:", data.keys())

# Extract Q-tensor components (adjust names if necessary)
Q11 = data["Q11_matrix"]
Q12 = data["Q12_matrix"]
Q13 = data["Q13_matrix"]
Q22 = data["Q22_matrix"]
Q23 = data["Q23_matrix"]
Q33 = data["Q33_matrix"]

print("Component shapes (MATLAB):", Q11.shape)

# ------------------------------------------------------
# 3. Convert to Nemaktis format
# MATLAB arrays: (Ny, Nx, Nz)
# Nemaktis expects: (Nz, Ny, Nx, 5)
# ------------------------------------------------------
Q11 = np.moveaxis(Q11, -1, 0)
Q12 = np.moveaxis(Q12, -1, 0)
Q13 = np.moveaxis(Q13, -1, 0)
Q22 = np.moveaxis(Q22, -1, 0)
Q23 = np.moveaxis(Q23, -1, 0)
Q33 = np.moveaxis(Q33, -1, 0)

Nz, Ny, Nx = Q11.shape
print(f"Field size: Nx={Nx}, Ny={Ny}, Nz={Nz}")

# Stack 5 independent components: Qxx, Qyy, Qxy, Qxz, Qyz
Q = np.stack([Q11, Q22, Q12, Q13, Q23], axis=-1)
Q = Q.astype(np.float64)
Q = np.ascontiguousarray(Q)  # critical for Nemaktis

print("Q tensor shape for Nemaktis:", Q.shape)  # should be (Nz, Ny, Nx, 5)

# ------------------------------------------------------
# 4. Initialize Nemaktis field
# ------------------------------------------------------
field = nm.QTensorField(
    mesh_lengths=(Nx, Ny, Nz),       # can just use voxel counts
    mesh_dimensions=(Nx, Ny, Nz)
)

# print(f"field shape: {field.shape}")
print(f"Q shape: {Q.shape}")
print(f"Nx: {Nx}")
print(f"Ny: {Ny}")
print(f"Nz: {Nz}")

Q = np.transpose(Q, (2, 1, 0, 3))

field.vals = Q

# # ------------------------------------------------------
# # 5. Material and optical properties
# # ------------------------------------------------------
# material = nm.LCMaterial(
#     lc_field=field,
#     ne=1.7,       # extraordinary index
#     no=1.5,       # ordinary index
#     nhost=1.0,
#     nin=1.0,
#     nout=1.0
# )

# sim = nm.LightPropagator(
#     material=material,
#     wavelengths=[0.55],   # 550 nm green light
#     max_NA_objective=0.4,
#     max_NA_condenser=0.0
# )

# # ------------------------------------------------------
# # 6. Propagate and generate image
# # ------------------------------------------------------
# print("Simulating optical propagation...")
# out_fields = sim.propagate_fields(method="dtmm")

# viewer = nm.FieldViewer(out_fields)
# viewer.plot()