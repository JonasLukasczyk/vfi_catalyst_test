import paraview

paraview.compatibility.major = 6
paraview.compatibility.minor = 1

from paraview.simple import *

from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
from vtkmodules.vtkRenderingCore import vtkResizingWindowToImageFilter
from vtkmodules.util.numpy_support import vtk_to_numpy

import numpy as np

from pathlib import Path
from PIL import Image

import pycinema
import pycinema.filters

# image buffer
IMAGES = []

# pycinema image interpolator
interpolator = None
if True:
    # FILM
    interpolator = pycinema.filters.ImageInterpolator()
    interpolator.inputs.adaptive.set(True,False)
    interpolator.inputs.model_path.set('film_net_fp32.pt',False)

else:
    # RIFE
    interpolator = pycinema.filters.ImageInterpolator2()


# image metrics
libra = pycinema.filters.Libra()

# color mapping and annotation
ColorMapping_0 = pycinema.filters.ColorMapping()
ColorMapping_0.inputs.map.set("plasma", False)
ColorMapping_0.inputs.nan.set((1, 1, 1, 1), False)
ColorMapping_0.inputs.range.set((0.0, 60.0), False)
ColorMapping_0.inputs.channel.set("error", False)
ColorMapping_0.inputs.images.set(libra.outputs.images, False)

ImageAnnotation_0 = pycinema.filters.ImageAnnotation()
ImageAnnotation_0.inputs.images.set(ColorMapping_0.outputs.images, False)
ImageAnnotation_0.inputs.xy.set((220, 200), False)
ImageAnnotation_0.inputs.size.set(15, False)
ImageAnnotation_0.inputs.spacing.set(0, False)
ImageAnnotation_0.inputs.color.set((), False)
ImageAnnotation_0.inputs.ignore.set(['^file', '^id'], False)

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
    OrientationAxesVisibility = 0,
    Background=[0.0, 0.0, 0.0],
)
SetActiveView(render_view)


# A layout is not strictly required for one off-screen view, but keeping
# it matches the state file.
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


# # Scalar bar is optional. Remove this section when you only want the volume.
# scalar_bar = GetScalarBar(color_lut, render_view)
# scalar_bar.Set(
#     Title=scalar_name,
#     ComponentTitle="",
# )
# scalar_bar.Visibility = 1
# display.SetScalarBarVisibility(render_view, True)


# ---------------------------------------------------------------------
# Framebuffer capture
# ---------------------------------------------------------------------

render_window = render_view.SMProxy.GetRenderWindow()

window_to_image = vtkResizingWindowToImageFilter()
# window_to_image = vtkWindowToImageFilter()
window_to_image.SetInput(render_window)

# Read the completed back buffer after Render().
window_to_image.SetSize(512,512)
# window_to_image.ReadFrontBufferOff()

# Render() is called explicitly below, so do not let this filter initiate
# an additional render.
# window_to_image.ShouldRerenderOff()

# Use RGB for an array with shape (height, width, 3).
window_to_image.SetInputBufferTypeToRGBA()


def save_png(image: np.ndarray, filename: str | Path) -> None:
    """
    Save an RGB or RGBA uint8 NumPy image to a PNG file.

    Parameters
    ----------
    image
        Shape (H, W, 3) or (H, W, 4), dtype=np.uint8.
    filename
        Output PNG filename.
    """
    image = np.ascontiguousarray(image)

    if image.dtype != np.uint8:
        raise ValueError("Image must have dtype uint8.")

    if image.ndim != 3:
        raise ValueError("Image must have shape (H, W, C).")

    if image.shape[2] == 3:
        mode = "RGB"
    elif image.shape[2] == 4:
        mode = "RGBA"
    else:
        raise ValueError("Expected 3 or 4 channels.")

    Image.fromarray(image, mode=mode).save(filename)

def capture_render_view() -> np.ndarray:
    """Render the view and return an owned RGB NumPy image."""

    Render(render_view)

    window_to_image.Modified()
    window_to_image.Update()

    vtk_image = window_to_image.GetOutput()

    width, height, depth = vtk_image.GetDimensions()
    if depth != 1:
        raise RuntimeError(
            f"Unexpected framebuffer dimensions: "
            f"{width} x {height} x {depth}"
        )

    vtk_scalars = vtk_image.GetPointData().GetScalars()
    if vtk_scalars is None:
        raise RuntimeError("Framebuffer capture produced no pixel array")

    components = vtk_scalars.GetNumberOfComponents()

    image = vtk_to_numpy(vtk_scalars)
    image = image.reshape(height, width, components)

    image = np.flipud(image).copy()

    return image


# ---------------------------------------------------------------------
# Catalyst callbacks
# ---------------------------------------------------------------------

def catalyst_initialize():
    print("[pipeline] initialized", flush=True)


def catalyst_execute(info):
    print(
        f"[pipeline] cycle={info.cycle}, time={info.time}",
        flush=True,
    )

    grid.UpdatePipeline(info.time)

    data_info = grid.GetDataInformation()
    print(
        f"[pipeline] input type="
        f"{data_info.GetDataSetTypeAsString()}",
        flush=True,
    )

    latest_image = capture_render_view()

    print(
        f"[pipeline] captured image: "
        f"shape={latest_image.shape}, "
        f"dtype={latest_image.dtype}, "
        f"bytes={latest_image.nbytes}",
        flush=True,
    )

    # save_png(latest_image, f"output/frame_{info.cycle:04d}.png")

    IMAGES.append(latest_image)


def addAlphaChannel(rgb):
    return np.dstack((rgb, np.full(rgb.shape[:2], 255, dtype=rgb.dtype)))

def catalyst_finalize():
    print("[pipeline] finalized", flush=True)

    # write images to disk
    for idx,i in enumerate(IMAGES):
        save_png(i, "output/frame_"+str(idx)+"_.png")
    # as a test just interpolate between timestep 0 and 2
    images = [

        pycinema.Image(
                {
                    'rgba': addAlphaChannel(IMAGES[0]),
                },
                {
                    'time': 0,
                }
            ),

        pycinema.Image(
                {
                    'rgba': addAlphaChannel(IMAGES[2]),
                },
                {
                    'time': 2,
                }
            )

    ]

    # compute interpolated image at timestep 1
    interpolator.inputs.images.set(images, False)
    interpolator.inputs.nFrames.set(1, False)
    interpolator.update()

    # write interpolated image to disk
    save_png(interpolator.outputs.images.get()[1].channels['rgba'], f"output/frame_1_int.png")

    # compare interpolated image at timestep 1 to ground truth
    libra.inputs.imagesA.set([
        pycinema.Image(
            {
                'rgba': addAlphaChannel(IMAGES[1]),
                },
            {
                'time': 1,
                }
            )
        ],False)
    libra.inputs.imagesB.set([
        interpolator.outputs.images.get()[1],
    ],False)

    ImageAnnotation_0.update()

    diff_image = ImageAnnotation_0.outputs.images.get()[0]
    diff_msssim = diff_image.meta['MS-SSIM']
    print(diff_msssim)


    save_png(ImageAnnotation_0.outputs.images.get()[0].channels['rgba'], f"output/frame_1_diff.png")

