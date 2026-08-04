from paraview.simple import *

grid = TrivialProducer(registrationName="grid")

def catalyst_initialize():
    print('[pipeline] init')
    pass

def catalyst_execute(info):
    timestep = info.cycle
    time = info.time

    grid = FindSource("grid")
    if grid is None:
        raise RuntimeError("Catalyst input channel 'grid' was not found")

    grid.UpdatePipeline(time)

    print(
        f"[pipeline] timestep={timestep}, time={time}",
        flush=True,
    )

    data_info = grid.GetDataInformation()
    print(
        f"[pipeline] dataset type: "
        f"{data_info.GetDataSetTypeAsString()}",
        flush=True,
    )
    print(
        f"[pipeline] bounds: {data_info.GetBounds()}",
        flush=True,
    )


def catalyst_finalize():
    print("[pipeline] finalize")
