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

# Stored keyframes are written here.
OUTPUT_DIRECTORY = Path("output")

# Debug images are written here using a flat naming convention:
#
# frame_i.png       Ground-truth rendering at simulation time i
# frame_i_int.png   Interpolated rendering at simulation time i
# frame_i_diff.png  Difference visualization at simulation time i
DEBUG_OUTPUT_DIRECTORY = Path("output_debug")

# Enable or disable debug-image generation.
DEBUG_ENABLED = True
# DEBUG_ENABLED = False

# Every reconstructed interior image must have an MS-SSIM value greater
# than or equal to this threshold.
MS_SSIM_THRESHOLD = 0.998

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

# Identifiers for keyframes already written to disk.
SAVED_KEYFRAMES = set()

# Statistics printed during finalization.
TOTAL_RENDERED_IMAGES = 0
TOTAL_INTERVAL_TESTS = 0

# ---------------------------------------------------------------------
# PyCinema filters
# ---------------------------------------------------------------------

if USE_FILM:
    interpolator = pycinema.filters.ImageInterpolator()
    interpolator.inputs.adaptive.set(True, False)
    interpolator.inputs.model_path.set(FILM_MODEL_PATH, False)
else:
    interpolator = pycinema.filters.ImageInterpolator2()

# Compute image-quality metrics between ground-truth and interpolated
# images.
libra = pycinema.filters.Libra()
libra.inputs.metrics.set(["MS-SSIM"], False)

# Map Libra's error channel to a visible colormap for debug output.
difference_mapping = pycinema.filters.ColorMapping()
difference_mapping.inputs.map.set("plasma", False)
difference_mapping.inputs.nan.set((1, 1, 1, 1), False)
difference_mapping.inputs.range.set((0.0, 20.0), False)
difference_mapping.inputs.channel.set("error", False)
difference_mapping.inputs.images.set(libra.outputs.images, False)

# Add metric metadata to the difference images.
difference_annotation = pycinema.filters.ImageAnnotation()
difference_annotation.inputs.images.set(difference_mapping.outputs.images,False)
difference_annotation.inputs.xy.set((220, 200), False)
difference_annotation.inputs.size.set(15, False)
difference_annotation.inputs.spacing.set(0, False)
difference_annotation.inputs.color.set((), False)
difference_annotation.inputs.ignore.set(["^file", "^id"],False)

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
    UseToneMapping=1,
    Exposure=1.1,
    CenterOfRotation=[-1.1849682778120041e-05, 900000.00000255, 5.749985575675964e-06],
    CameraPosition=[7348724.223420893, 2662789.909085992, 5627713.079546011],
    CameraFocalPoint=[209451.78793137558, 560242.7013696271, -135510.55217661307],
    CameraViewUp=[-0.16360652257150177, 0.9746067424644167, -0.1528875512098976],
    CameraViewAngle=24.565270634337498,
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

scalar_name = "scalars"

color_lut = GetColorTransferFunction(scalar_name)
color_lut.Set(
    AutomaticRescaleRangeMode='Never',
    RGBPoints=GenerateRGBPoints(
        preset_name='Fast',
        range_min=0.3,
        range_max=1.9,
    ),
    ScalarRangeInitialized=1.0,
)

opacity_function = GetOpacityTransferFunction(scalar_name)
opacity_function.Set(
    Points=[0.3, 0.0, 0.5, 0.0, 0.3372092882792155, 0.0, 0.5, 0.0, 0.6534883817036946, 0.2053571492433548, 0.5, 0.0, 0.9767441590627031, 0.0, 0.5, 0.0, 1.1093023459116615, 0.1071428656578064, 0.5, 0.0, 1.3139534632364906, 0.0, 0.5, 0.0, 1.9, 0.660714328289032, 0.5, 0.0],
    ScalarRangeInitialized=1,
)

display.Set(
    Representation='Volume',
    ColorArrayName=['POINTS', scalar_name],
    LookupTable=color_lut,
    ScalarOpacityUnitDistance=15000,
    # ScalarOpacityUnitDistance=11815.152683731627,
    ScalarOpacityFunction=opacity_function,
    Shade=1,
    GlobalIlluminationReach=0.4,
    VolumetricScatteringBlending=2.0,
)

display.ScaleTransferFunction.Points = [0.0, 0.0, 0.5, 0.0, 2.9912964785515612, 1.0, 0.5, 0.0]

display.OpacityTransferFunction.Points = [0.0, 0.0, 0.5, 0.0, 2.9912964785515612, 1.0, 0.5, 0.0]

display.SliceFunction.Origin = [-1.1849682778120041e-05, 900000.00000255, 5.749985575675964e-06]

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


def format_time(value: float) -> str:
    """
    Convert a simulation time into a compact filename-safe string.

    Integral times are written without a decimal point. Nonintegral times
    are written with up to twelve significant digits.
    """

    value = float(value)

    if value.is_integer():
        return str(int(value))

    return f"{value:.12g}"


def frame_stem(frame: dict) -> str:
    """
    Return the common filename stem for a frame.
    """

    return f"frame_{format_time(frame['time'])}"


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


def save_keyframe(frame: dict, reason: str) -> None:
    """
    Write a frame to the keyframe output directory unless it has already
    been stored.
    """

    identifier = frame_stem(frame)

    if identifier in SAVED_KEYFRAMES:
        return

    filename = OUTPUT_DIRECTORY / f"{identifier}.png"

    save_png(frame["image"], filename)
    SAVED_KEYFRAMES.add(identifier)

    print(
        f"[keyframe] stored time={frame['time']}, "
        f"cycle={frame['cycle']}, "
        f"reason={reason}, "
        f"filename={filename}",
        flush=True,
    )


# ---------------------------------------------------------------------
# Interpolation and quality evaluation
# ---------------------------------------------------------------------

def interpolate_interval(frames: list) -> list:
    """
    Reconstruct all interior images of an arbitrary frame interval.

    Parameters
    ----------
    frames
        Ordered frame dictionaries. The first and last images are used as
        interpolation endpoints.

    Returns
    -------
    list
        Reconstructed interior PyCinema images in temporal order.
    """

    interior_count = len(frames) - 2

    if interior_count < 1:
        return []

    endpoint_images = [
        make_pycinema_image(frames[0]),
        make_pycinema_image(frames[-1]),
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


def evaluate_interval(
    frames: list,
    create_difference_images: bool = False,
) -> tuple[bool, float, list, list]:
    """
    Evaluate an interpolation interval using MS-SSIM.

    Parameters
    ----------
    frames
        Ordered frame dictionaries containing the endpoints and all
        ground-truth interior images.
    create_difference_images
        When True, also execute the difference-image pipeline.

    Returns
    -------
    accepted
        True when every reconstructed image satisfies the configured
        MS-SSIM threshold.
    minimum_msssim
        Minimum MS-SSIM over all interior frames.
    reconstructed_images
        Reconstructed interior PyCinema images.
    difference_images
        Annotated difference images when requested, otherwise an empty
        list.
    """

    if len(frames) < 3:
        return True, 1.0, [], []

    reconstructed_images = interpolate_interval(frames)

    ground_truth_images = [
        make_pycinema_image(frame)
        for frame in frames[1:-1]
    ]

    libra.inputs.imagesA.set(ground_truth_images, False)
    libra.inputs.imagesB.set(reconstructed_images, False)
    libra.update()

    comparison_images = list(libra.outputs.images.get())

    if len(comparison_images) != len(ground_truth_images):
        raise RuntimeError(
            "Unexpected number of Libra outputs: "
            f"expected {len(ground_truth_images)}, "
            f"received {len(comparison_images)}."
        )

    msssim_values = []

    for frame, comparison_image in zip(
        frames[1:-1],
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
                f"time {frame['time']}: {value}"
            )

        msssim_values.append(value)

    difference_images = []

    if create_difference_images:
        difference_annotation.update()
        difference_images = list(
            difference_annotation.outputs.images.get()
        )

        if len(difference_images) != len(ground_truth_images):
            raise RuntimeError(
                "Unexpected number of difference images: "
                f"expected {len(ground_truth_images)}, "
                f"received {len(difference_images)}."
            )

    minimum_msssim = min(msssim_values)
    accepted = minimum_msssim >= MS_SSIM_THRESHOLD

    return (
        accepted,
        minimum_msssim,
        reconstructed_images,
        difference_images,
    )


def write_debug_interval(frames: list) -> None:
    """
    Write debug images for every interior frame of a finalized interval.

    Endpoint keyframes are intentionally omitted because they do not have
    interpolation partners.

    For each interior simulation time i, this function writes:

    frame_i.png       ground-truth rendering
    frame_i_int.png   interpolated rendering
    frame_i_diff.png  annotated difference visualization
    """

    if not DEBUG_ENABLED or len(frames) < 3:
        return

    _, _, reconstructed_images, difference_images = evaluate_interval(
        frames,
        create_difference_images=True,
    )

    for frame, reconstructed, difference in zip(
        frames[1:-1],
        reconstructed_images,
        difference_images,
    ):
        stem = frame_stem(frame)

        save_png(
            frame["image"],
            DEBUG_OUTPUT_DIRECTORY / f"{stem}.png",
        )

        save_png(
            reconstructed.channels["rgba"],
            DEBUG_OUTPUT_DIRECTORY / f"{stem}_int.png",
        )

        save_png(
            difference.channels["rgba"],
            DEBUG_OUTPUT_DIRECTORY / f"{stem}_diff.png",
        )

    print(
        f"[debug] wrote {len(frames) - 2} comparisons for interval "
        f"{frames[0]['time']} -> {frames[-1]['time']}",
        flush=True,
    )


# ---------------------------------------------------------------------
# Greedy keyframe selection
# ---------------------------------------------------------------------

def process_new_frame(frame: dict) -> None:
    """
    Add a rendering and apply the online greedy selection algorithm.
    """

    global TOTAL_INTERVAL_TESTS

    BUFFER.append(frame)

    # The first image is always a keyframe.
    if len(BUFFER) == 1:
        save_keyframe(frame, reason="first frame")
        return

    # Two images define adjacent endpoints and contain no interior frame.
    if len(BUFFER) == 2:
        return

    accepted, minimum_msssim, _, _ = evaluate_interval(BUFFER)
    TOTAL_INTERVAL_TESTS += 1

    first_time = BUFFER[0]["time"]
    current_time = BUFFER[-1]["time"]

    print(
        f"[greedy] interval={first_time}->{current_time}, "
        f"interior_frames={len(BUFFER) - 2}, "
        f"minimum_MS-SSIM={minimum_msssim:.8f}, "
        f"threshold={MS_SSIM_THRESHOLD:.8f}, "
        f"accepted={accepted}",
        flush=True,
    )

    if accepted:
        # The current endpoint remains a candidate.
        #
        # All interior ground-truth images remain buffered because the
        # interval may be extended at the next simulation timestep.
        return

    # Extending the interval to the current frame violated the threshold.
    #
    # The previous frame becomes the new keyframe because the interval
    # ending at that frame was the last accepted interval.
    previous_frame = BUFFER[-2]
    current_frame = BUFFER[-1]

    # BUFFER[:-1] is the last accepted keyframe-to-keyframe interval.
    #
    # Debug output is generated before the buffer is modified.
    write_debug_interval(BUFFER[:-1])

    save_keyframe(
        previous_frame,
        reason=(
            "next candidate violated "
            f"MS-SSIM threshold {MS_SSIM_THRESHOLD}"
        ),
    )

    # Discard frames that are no longer required.
    #
    # The newly committed keyframe begins the next candidate interval,
    # while the current rendering becomes the new endpoint candidate.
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
    """
    Initialize output directories and report the active configuration.
    """

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if DEBUG_ENABLED:
        DEBUG_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    print(
        "[pipeline] initialized "
        f"with MS-SSIM threshold={MS_SSIM_THRESHOLD}, "
        f"debug_enabled={DEBUG_ENABLED}",
        flush=True,
    )


def catalyst_execute(info):
    """
    Render and process the current Catalyst timestep.
    """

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
    """
    Store the final keyframe, emit debug output for the final interval,
    and print summary statistics.
    """

    print("[pipeline] finalizing", flush=True)

    if BUFFER:
        # The remaining buffer is the final accepted interval.
        write_debug_interval(BUFFER)

        # The final simulation rendering is always a keyframe.
        save_keyframe(
            BUFFER[-1],
            reason="final frame",
        )

    stored_count = len(SAVED_KEYFRAMES)
    omitted_count = TOTAL_RENDERED_IMAGES - stored_count

    if TOTAL_RENDERED_IMAGES > 0:
        reduction = omitted_count / TOTAL_RENDERED_IMAGES
    else:
        reduction = 0.0

    print("[pipeline] finalized", flush=True)

    print(
        "[summary] "
        f"rendered_images={TOTAL_RENDERED_IMAGES}, "
        f"stored_keyframes={stored_count}, "
        f"omitted_images={omitted_count}, "
        f"storage_reduction={100.0 * reduction:.2f}%, "
        f"interval_tests={TOTAL_INTERVAL_TESTS}",
        flush=True,
    )

    BUFFER.clear()
