from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_extra_types.color import Color
from pydantic_settings import SettingsConfigDict

from ... import CONFIG_PATH
from ...services.config.baseconfig import BaseConfig

########################################################################################################################


AlignmentMode = Literal["full", "oval"]
"""Options for which set of landmarks to use for weighting in the least squares alignment step, with 'full' using all facial features and 'oval' focusing on the face oval."""

########################################################################################################################


class FaceswapTargetImage(BaseModel):
    """Defines a target image configuration."""

    key: str = Field(
        default="unnamed_image",
        description="Unique key to identify the target image. Should be a lowercase string with no spaces, e.g. 'mr_bean'.",
    )
    name: str = Field(
        default="Unnamed Image",
        description="Name of the target image.",
    )
    image: Path = Field(
        default=Path("userdata/demoassets/faceswap/faceswap-sample.png"),
        description="Path to the target image to swap faces with.",
    )


class FaceswapSettings(BaseModel):
    model_config = SettingsConfigDict(
        title="Settings related to the faceswap algorithm and composition of the swapped face onto the target image.",
    )
    advanced_blending: bool = Field(
        default=True,
        description="Whether to use advanced Poisson image editing for composition (True) or simple alpha blending (False).",
    )
    alignment_mode: AlignmentMode = Field(
        default="oval",
        description="Which set of landmarks to use for weighting in the least squares alignment step, with 'full' using all facial features and 'oval' focusing on the face oval.",
    )
    blur_mask: bool = Field(
        default=True,
        description="Whether to apply a blur to the face mask before compositing, which can help create smoother transitions between the swapped face and the target image.",
    )
    mask_cutoff_angle: float = Field(
        default=85.0,
        description="Cutoff angle in degrees for determining vertex visibility when computing alpha values for rasterization. Vertices with normals facing away from the view direction beyond this angle will be masked out to avoid artifacts from occluded regions.",
        ge=45.0,
        le=90.0,
    )
    color_match: bool = Field(
        default=True,
        description="Whether to perform color matching (using the Reinhard method in LAB color space) of the swapped face region to the target image region, which can help improve visual consistency.",
    )
    num_faces: int = Field(
        default=5,
        description="Maximum number of faces to detect and swap in the input image. If more faces are detected, only the largest ones up to this limit will be processed.",
        ge=1,
        le=20,
    )
    thumbnail_size: float = Field(
        default=0.2,
        description="Size of the embedded thumbnail image as a fraction of the original image size.",
        ge=0.0,
        le=1.0,
    )
    thumbnail_margin: float = Field(
        default=0.025,
        description="Margin around the embedded thumbnail image as a fraction of the original image size.",
        ge=0.0,
        le=0.5,
    )
    overlay_opacity: float = Field(
        default=0.33,
        description="Opacity of the face oval overlay, in the range [0, 1], where 0 is fully transparent and 1 is fully opaque.",
        ge=0.0,
        le=1.0,
    )
    overlay_colors: list[Color] = Field(
        default_factory=lambda: [
            Color("#FF8800"),
            Color("#00C8FF"),
            Color("#FFC8C8"),
            Color("#B4FF00"),
            Color("#C878FF"),
        ],
        description="List of colors to use for the face oval overlays. Should be a list of valid color strings (e.g. hex codes like '#FF0000' or color names like 'red').",
        min_length=1,
    )
    output_dimensions: list[int] = Field(
        default=[2000, 1333],
        description="Output dimensions (width, height in any arbitrary unit) of the final image (with frame). This setting is needed to correctly adjust the position of the embedded thumbnail, as the final image may be cropped.",
        min_length=2,
        max_length=2,
    )


########################################################################################################################

DEFAULT_FACESWAP_TARGET_IMAGES = [
    FaceswapTargetImage(
        key="mr_bean",
        name="Mr. Bean",
        image=Path("userdata/demoassets/faceswap/faceswap-sample.png"),
    ),
]

########################################################################################################################


class FilterFaceswapConfig(BaseConfig):
    model_config = SettingsConfigDict(
        title="FaceSwap Filter Plugin Config",
        json_file=f"{CONFIG_PATH}plugin_filter_faceswap.json",
        env_prefix="filter-faceswap-",
    )
    targets: list[FaceswapTargetImage] = DEFAULT_FACESWAP_TARGET_IMAGES
    settings: FaceswapSettings = FaceswapSettings()
