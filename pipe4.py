import paraview

paraview.compatibility.major = 6
paraview.compatibility.minor = 1

from paraview.simple import *

from vtkmodules.vtkRenderingCore import vtkResizingWindowToImageFilter
from vtkmodules.util.numpy_support import vtk_to_numpy

import numpy as np

from pathlib import Path
from PIL import Image

import pycinema
import pycinema.filters


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

OUTPUT_DIRECTORY = Path("output")

# Every reconstructed interior image must have an MS-SSIM value greater
# than or equal to this threshold.
MS_SSIM_THRESHOLD = 0.995

# Select the VFI model.
USE_FILM = True

FILM_MODEL_PATH = "film_net_fp32.pt"


# ---------------------------------------------------------------------
# Greedy keyframe-selection state
# ---------------------------------------------------------------------

# BUFFER contains the current candidate interpolation interval.
#
# BUFFER[0]  is the most recently stored keyframe.
# BUFFER[-1] is the newest rendering.
# BUFFER[1:-1] contains the ground-truth interior images.
#
# Each entry is a dictionary with:
#
# {
#     "cycle": simulation cycle,
#     "time": simulation time,
#     "image": RGBA uint8 NumPy image,
# }
BUFFER = []

# Cycles already written as keyframes.
SAVED_KEYFRAME_CYCLES = set()

# Statistics printed during finalization.
TOTAL_RENDERED_IMAGES = 0
TOTAL_INTERPOLATION_TESTS = 0


# ---------------------------------------------------------------------
# PyCinema filters
# ---------------------------------------------------------------------

if USE_FILM:
    interpolator = pycinema.filters.ImageInterpolator()
    interpolator.inputs.adaptive.set(True, False)
    interpolator.inputs.model_path.set(FILM_MODEL_PATH, False)
else:
    interpolator = pycinema.filters.ImageInterpolator2()

libra = pycinema.filters.Libra()
libra.inputs.metrics.set(['MS-SSIM'],True)

# ---------------------------------------------------------------------
# ParaView setup
# ---------------------------------------------------------------------

paraview.simple._DisableFirstRenderCameraReset()
print("[pipeline] loading volume-rendering pipeline", flush=True)
# ---------------------------------------------------------------------
# Incoming Catalyst channel
# ---------------------------------------------------------------------

# The registration name must match:
#
# node["catalyst/channels/grid"]
#
grid = TrivialProducer(registrationName="grid")

# ---------------------------------------------------------------------
# Render view
# ---------------------------------------------------------------------
render_view = CreateView("RenderView")
render_view.Set(
    ViewSize=[512, 512],
    CenterOfRotation=[31.5, 31.5, 31.5],
    CameraPosition=[
        230.91532146488214,
        -33.37595657553132,
        52.99811129345846,
    ],
    CameraFocalPoint=[
        31.499999999999993,
        31.499999999999854,
        31.5000000000001,
    ],
    CameraViewUp=[
        -0.10115445035308035,
        0.018686758370143677,
        0.9946952207763855,
    ],
    UseColorPaletteForBackground=0,
    OrientationAxesVisibility=0,
    Background=[0.0, 0.0, 0.0],
)
SetActiveView(render_view)

layout = CreateLayout(name="Catalyst Layout")
layout.AssignView(0, render_view)
layout.SetSize(512, 512)

# ---------------------------------------------------------------------
# Volume representation
# ---------------------------------------------------------------------
display = Show(grid, render_view, "UniformGridRepresentation")
scalar_name = "ImageFile"
color_lut = GetColorTransferFunction(scalar_name)
color_lut.Set(
    RGBPoints=GenerateRGBPoints(
        range_min=0.0,
        range_max=127.61383819580078,
    ),
    ScalarRangeInitialized=1.0,
)
opacity_function = GetOpacityTransferFunction(scalar_name)
opacity_function.Set(
    Points=[
        0.0, 0.0, 0.5, 0.0,
        7.785459518432617, 0.0, 0.5, 0.0,
        18.955902099609375, 0.0, 0.5, 0.0,
        127.61383819580078, 1.0, 0.5, 0.0,
    ],
    ScalarRangeInitialized=1,
)
display.Set(
    Representation="Volume",
    ColorArrayName=["POINTS", scalar_name],
    LookupTable=color_lut,
    ScalarOpacityUnitDistance=1.7320508075688774,
    ScalarOpacityFunction=opacity_function,
    Shade=1,
    GlobalIlluminationReach=0.63,
    VolumetricScatteringBlending=1.1,
    VolumeAnisotropy=0.08000000000000007,
)
display.ScaleTransferFunction.Points = [
    0.0, 0.0, 0.5, 0.0,
    127.61383819580078, 1.0, 0.5, 0.0,
]
display.OpacityTransferFunction.Points = [
    0.0, 0.0, 0.5, 0.0,
    127.61383819580078, 1.0, 0.5, 0.0,
]
display.SliceFunction.Origin = [31.5, 31.5, 31.5]

# ---------------------------------------------------------------------
# Framebuffer capture
# ---------------------------------------------------------------------

render_window = render_view.SMProxy.GetRenderWindow()

window_to_image = vtkResizingWindowToImageFilter()
window_to_image.SetInput(render_window)
window_to_image.SetSize(512, 512)
window_to_image.SetInputBufferTypeToRGBA()


# ---------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------

def ensure_rgba(image: np.ndarray) -> np.ndarray:
    """
    Return a contiguous RGBA uint8 image.

    RGB input receives an opaque alpha channel.
    RGBA input is returned without adding another channel.
    """

    image = np.asarray(image)

    if image.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 image data, received {image.dtype}."
        )

    if image.ndim != 3:
        raise ValueError(
            f"Expected an H x W x C image, received shape {image.shape}."
        )

    if image.shape[2] == 4:
        return np.ascontiguousarray(image)

    if image.shape[2] == 3:
        alpha = np.full(
            image.shape[:2] + (1,),
            255,
            dtype=np.uint8,
        )
        return np.ascontiguousarray(
            np.concatenate((image, alpha), axis=2)
        )

    raise ValueError(
        f"Expected 3 or 4 image channels, received {image.shape[2]}."
    )


def save_png(image: np.ndarray, filename: str | Path) -> None:
    """
    Save an RGB or RGBA uint8 NumPy image as a PNG.
    """

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    image = np.ascontiguousarray(image)

    if image.dtype != np.uint8:
        raise ValueError("Image must have dtype uint8.")

    if image.ndim != 3:
        raise ValueError("Image must have shape H x W x C.")

    if image.shape[2] == 3:
        mode = "RGB"
    elif image.shape[2] == 4:
        mode = "RGBA"
    else:
        raise ValueError("Expected 3 or 4 image channels.")

    Image.fromarray(image, mode=mode).save(filename)


def capture_render_view() -> np.ndarray:
    """
    Render the current ParaView view and return an owned RGBA image.
    """

    Render(render_view)

    window_to_image.Modified()
    window_to_image.Update()

    vtk_image = window_to_image.GetOutput()

    width, height, depth = vtk_image.GetDimensions()

    if depth != 1:
        raise RuntimeError(
            "Unexpected framebuffer dimensions: "
            f"{width} x {height} x {depth}"
        )

    vtk_scalars = vtk_image.GetPointData().GetScalars()

    if vtk_scalars is None:
        raise RuntimeError(
            "Framebuffer capture produced no pixel array."
        )

    components = vtk_scalars.GetNumberOfComponents()

    image = vtk_to_numpy(vtk_scalars)
    image = image.reshape(height, width, components)

    # VTK stores the framebuffer with the vertical orientation reversed
    # relative to conventional image coordinates.
    image = np.flipud(image).copy()

    return ensure_rgba(image)


def make_pycinema_image(frame: dict) -> pycinema.Image:
    """
    Convert a buffered rendering into a PyCinema image.
    """

    return pycinema.Image(
        {
            "rgba": ensure_rgba(frame["image"]),
        },
        {
            "cycle": frame["cycle"],
            "time": frame["time"],
        },
    )


def keyframe_filename(frame: dict) -> Path:
    """
    Construct the PNG filename for a stored keyframe.
    """

    return OUTPUT_DIRECTORY / f"frame_{int(frame['cycle']):06d}.png"


def save_keyframe(frame: dict, reason: str) -> None:
    """
    Write a frame to disk unless its cycle was already stored.
    """

    cycle = int(frame["cycle"])

    if cycle in SAVED_KEYFRAME_CYCLES:
        return

    filename = keyframe_filename(frame)
    save_png(frame["image"], filename)

    SAVED_KEYFRAME_CYCLES.add(cycle)

    print(
        f"[keyframe] stored cycle={cycle}, "
        f"time={frame['time']}, "
        f"reason={reason}, "
        f"filename={filename}",
        flush=True,
    )


# ---------------------------------------------------------------------
# Interpolation and quality evaluation
# ---------------------------------------------------------------------

def interpolate_current_buffer() -> list:
    """
    Reconstruct all interior frames in the current buffer.

    Returns
    -------
    list
        The reconstructed interior PyCinema images in temporal order.
    """

    interior_count = len(BUFFER) - 2

    if interior_count < 1:
        return []

    endpoint_images = [
        make_pycinema_image(BUFFER[0]),
        make_pycinema_image(BUFFER[-1]),
    ]

    interpolator.inputs.images.set(endpoint_images, False)
    interpolator.inputs.nFrames.set(interior_count, False)
    interpolator.update()

    output_images = list(interpolator.outputs.images.get())

    expected_output_count = interior_count + 2

    if len(output_images) != expected_output_count:
        raise RuntimeError(
            "Unexpected number of interpolator outputs: "
            f"expected {expected_output_count}, "
            f"received {len(output_images)}."
        )

    # PyCinema returns:
    #
    # [first endpoint, reconstructed interiors..., second endpoint]
    return output_images[1:-1]


def compute_msssim_values(
    reconstructed_images: list,
) -> list[float]:
    """
    Compare reconstructed images with their buffered ground truths.
    """

    interior_frames = BUFFER[1:-1]

    if len(reconstructed_images) != len(interior_frames):
        raise RuntimeError(
            "The number of reconstructed images does not match "
            "the number of ground-truth interior images."
        )

    ground_truth_images = [
        make_pycinema_image(frame)
        for frame in interior_frames
    ]

    libra.inputs.imagesA.set(ground_truth_images, False)
    libra.inputs.imagesB.set(reconstructed_images, False)
    libra.update()

    comparison_images = list(libra.outputs.images.get())

    if len(comparison_images) != len(interior_frames):
        raise RuntimeError(
            "Unexpected number of Libra outputs: "
            f"expected {len(interior_frames)}, "
            f"received {len(comparison_images)}."
        )

    values = []

    for frame, comparison_image in zip(
        interior_frames,
        comparison_images,
    ):
        if "MS-SSIM" not in comparison_image.meta:
            raise RuntimeError(
                "Libra output does not contain an 'MS-SSIM' metric."
            )

        value = float(comparison_image.meta["MS-SSIM"])

        if not np.isfinite(value):
            raise RuntimeError(
                "Libra produced a non-finite MS-SSIM value for "
                f"cycle {frame['cycle']}: {value}"
            )

        values.append(value)

    return values


def current_span_satisfies_threshold() -> tuple[bool, float]:
    """
    Evaluate the current keyframe candidate interval.

    Returns
    -------
    accepted
        True when every reconstructed interior frame satisfies the
        configured MS-SSIM threshold.
    minimum_msssim
        The minimum MS-SSIM value over the interval.
    """

    global TOTAL_INTERPOLATION_TESTS

    if len(BUFFER) < 3:
        # There are no interior images between two adjacent endpoints.
        return True, 1.0

    reconstructed_images = interpolate_current_buffer()
    msssim_values = compute_msssim_values(reconstructed_images)

    TOTAL_INTERPOLATION_TESTS += 1

    minimum_msssim = min(msssim_values)
    accepted = minimum_msssim >= MS_SSIM_THRESHOLD

    return accepted, minimum_msssim


# ---------------------------------------------------------------------
# Greedy keyframe selection
# ---------------------------------------------------------------------

def process_new_frame(frame: dict) -> None:
    """
    Add a rendering and apply the online greedy selection algorithm.
    """

    BUFFER.append(frame)

    # The first image is always a keyframe.
    if len(BUFFER) == 1:
        save_keyframe(frame, reason="first frame")
        return

    # Two images define adjacent endpoints and contain no interior frame.
    if len(BUFFER) == 2:
        return

    accepted, minimum_msssim = current_span_satisfies_threshold()

    first_cycle = int(BUFFER[0]["cycle"])
    current_cycle = int(BUFFER[-1]["cycle"])

    print(
        f"[greedy] interval={first_cycle}->{current_cycle}, "
        f"interior_frames={len(BUFFER) - 2}, "
        f"minimum_MS-SSIM={minimum_msssim:.8f}, "
        f"threshold={MS_SSIM_THRESHOLD:.8f}, "
        f"accepted={accepted}",
        flush=True,
    )

    if accepted:
        # The current endpoint remains a candidate.
        #
        # All interior ground-truth images must remain in memory because
        # the interval may be extended again at the next timestep.
        return

    # Extending the interval to the current frame violated the threshold.
    #
    # The previous frame is committed because the preceding iteration
    # established that the interval ending at that frame was valid.
    previous_frame = BUFFER[-2]
    current_frame = BUFFER[-1]

    save_keyframe(
        previous_frame,
        reason=(
            "next candidate violated "
            f"MS-SSIM threshold {MS_SSIM_THRESHOLD}"
        ),
    )

    # Discard all frames that are no longer required.
    #
    # The newly committed keyframe becomes the beginning of the next
    # candidate interval, and the current rendering becomes its endpoint.
    BUFFER.clear()
    BUFFER.extend(
        [
            previous_frame,
            current_frame,
        ]
    )


# ---------------------------------------------------------------------
# Catalyst callbacks
# ---------------------------------------------------------------------

def catalyst_initialize():
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    print(
        "[pipeline] initialized "
        f"with MS-SSIM threshold={MS_SSIM_THRESHOLD}",
        flush=True,
    )


def catalyst_execute(info):
    global TOTAL_RENDERED_IMAGES

    print(
        f"[pipeline] cycle={info.cycle}, time={info.time}",
        flush=True,
    )

    grid.UpdatePipeline(info.time)

    data_info = grid.GetDataInformation()

    print(
        "[pipeline] input type="
        f"{data_info.GetDataSetTypeAsString()}",
        flush=True,
    )

    latest_image = capture_render_view()

    TOTAL_RENDERED_IMAGES += 1

    print(
        "[pipeline] captured image: "
        f"shape={latest_image.shape}, "
        f"dtype={latest_image.dtype}, "
        f"bytes={latest_image.nbytes}",
        flush=True,
    )

    frame = {
        "cycle": int(info.cycle),
        "time": float(info.time),
        "image": latest_image,
    }

    process_new_frame(frame)


def catalyst_finalize():
    print("[pipeline] finalizing", flush=True)

    # The final simulation image is always stored as a keyframe.
    if BUFFER:
        save_keyframe(
            BUFFER[-1],
            reason="final frame",
        )

    stored_count = len(SAVED_KEYFRAME_CYCLES)
    omitted_count = TOTAL_RENDERED_IMAGES - stored_count

    if TOTAL_RENDERED_IMAGES > 0:
        reduction = omitted_count / TOTAL_RENDERED_IMAGES
    else:
        reduction = 0.0

    print(
        "[pipeline] finalized",
        flush=True,
    )

    print(
        "[summary] "
        f"rendered_images={TOTAL_RENDERED_IMAGES}, "
        f"stored_keyframes={stored_count}, "
        f"omitted_images={omitted_count}, "
        f"storage_reduction={100.0 * reduction:.2f}%, "
        f"interpolation_tests={TOTAL_INTERPOLATION_TESTS}",
        flush=True,
    )

    BUFFER.clear()
