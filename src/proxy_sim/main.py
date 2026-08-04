from __future__ import annotations

from pathlib import Path

import numpy as np
import catalyst
import catalyst_conduit as conduit

from vtkmodules.vtkIOXML import vtkXMLImageDataReader
from vtkmodules.util.numpy_support import vtk_to_numpy

def read_vti(path: Path):
    reader = vtkXMLImageDataReader()
    reader.SetFileName(str(path))

    reader.UpdateInformation()
    reader.GetPointDataArraySelection().DisableAllArrays()
    reader.GetPointDataArraySelection().EnableArray("v02")
    reader.GetPointDataArraySelection().EnableArray("v03")

    reader.Update()

    image = reader.GetOutput()

    dims = image.GetDimensions()
    origin = image.GetOrigin()
    spacing = image.GetSpacing()

    point_data = image.GetPointData()
    if point_data.GetNumberOfArrays() == 0:
        raise RuntimeError(f"{path} has no point-data arrays")

    v02 = point_data.GetArray('v02')
    v03 = point_data.GetArray('v03')

    v02_np = vtk_to_numpy(v02)
    v03_np = vtk_to_numpy(v03)

    values = v02_np + 2*v03_np

    # Catalyst/Blueprint expects a flat contiguous array.
    values = np.ascontiguousarray(values)

    return {
        "dims": dims,
        "origin": origin,
        "spacing": spacing,
        "array_name": "scalars",
        "values": values,
    }


def make_execute_node(step: int, time: float, timestep_data: dict) -> conduit.Node:
    nx, ny, nz = timestep_data["dims"]
    ox, oy, oz = timestep_data["origin"]
    sx, sy, sz = timestep_data["spacing"]
    array_name = timestep_data["array_name"]
    values = timestep_data["values"]

    node = conduit.Node()

    node["catalyst/state/timestep"] = step
    node["catalyst/state/time"] = time

    channel = node["catalyst/channels/grid"]
    channel["type"] = "mesh"

    mesh = channel["data"]

    mesh["coordsets/coords/type"] = "uniform"
    mesh["coordsets/coords/dims/i"] = nx
    mesh["coordsets/coords/dims/j"] = ny
    mesh["coordsets/coords/dims/k"] = nz

    mesh["coordsets/coords/origin/x"] = ox
    mesh["coordsets/coords/origin/y"] = oy
    mesh["coordsets/coords/origin/z"] = oz

    mesh["coordsets/coords/spacing/dx"] = sx
    mesh["coordsets/coords/spacing/dy"] = sy
    mesh["coordsets/coords/spacing/dz"] = sz

    mesh["topologies/mesh/type"] = "uniform"
    mesh["topologies/mesh/coordset"] = "coords"

    mesh[f"fields/{array_name}/association"] = "vertex"
    mesh[f"fields/{array_name}/topology"] = "mesh"
    mesh[f"fields/{array_name}/values"].set_external(values)

    return node


def initialize_catalyst(pipeline: Path) -> None:
    pipeline = pipeline.resolve()

    print(f"[demo] pipeline: {pipeline}", flush=True)
    print(f"[demo] pipeline exists: {pipeline.exists()}", flush=True)

    if not pipeline.is_file():
        raise FileNotFoundError(pipeline)

    node = conduit.Node()

    node["catalyst_load/implementation"] = "paraview"
    node["catalyst_load/search_paths/paraview"] = (
        "/home/jones/projects/catalyst-demo/install/lib/catalyst"
    )

    node["catalyst/scripts/pipe/filename"] = str(pipeline)

    print("[demo] initialize node:")
    print(node)

    catalyst.initialize(node)


def run(vti_files: list[Path], pipeline: Path) -> None:
    initialize_catalyst(pipeline)

    try:
        for step, vti_file in enumerate(vti_files):
            print(f"[demo] timestep {step}/{len(vti_files)} : {vti_file}")

            timestep_data = read_vti(vti_file)
            exec_node = make_execute_node(
                step=step,
                time=float(step),
                timestep_data=timestep_data,
            )

            catalyst.execute(exec_node)

    finally:
        catalyst.finalize(conduit.Node())


def main() -> None:


    root= '/mnt/archive/data/sci_vis_2018/yA31_500/'
    file_paths = sorted(str(f.resolve()) for f in Path(root).iterdir() if f.is_file())

    # file_paths = file_paths[40:41]


#     data_path = root + 'data/ViscousFingers.cdb/run01/'
#     file_paths = [
#             data_path+
# ('0000'+str(i))[-3:] + '_density_' + ('0000'+str(i))[-3:] + '_064_2.0.vti' for i in range(40,60,1)
#             ]

#     root = '/home/jones/projects/catalyst-demo/'
#     data_path = root + 'data/ViscousFingers.cdb/run01/'
#     file_paths = [
#             data_path+
# ('0000'+str(i))[-3:] + '_density_' + ('0000'+str(i))[-3:] + '_064_2.0.vti' for i in range(40,60,1)
#             ]
    file_paths = [Path(f) for f in file_paths]
    print(file_paths)
    pipeline_path = Path('/home/jones/projects/catalyst-demo/proxy-sim/pipe.py')
    run(file_paths, pipeline_path)

if __name__ == "__main__":
    main()
