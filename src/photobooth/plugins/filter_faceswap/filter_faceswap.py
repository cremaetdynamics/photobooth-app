import logging
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles, drawing_utils
from PIL import Image

from ...services.mediaprocessing.types import ProcessingTarget
from .. import hookimpl
from ..base_plugin import BaseFilter
from .config import FilterFaceswapConfig

logger = logging.getLogger(__name__)


class FilterFaceswap(BaseFilter[FilterFaceswapConfig]):
    def __init__(self):
        super().__init__()

        path_to_model = Path(__file__).parent.resolve() / "assets" / "face_landmarker.task"

        base_options = python.BaseOptions(model_asset_path=str(path_to_model))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            output_face_blendshapes=False,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self._config: FilterFaceswapConfig = FilterFaceswapConfig()
        self._face_landmarker = vision.FaceLandmarker.create_from_options(options)

    @hookimpl
    def mp_avail_filter(self) -> list[str]:
        return list(sorted(self.unify(f) for f in ["test"]))

    @hookimpl
    def mp_userselectable_filter(self) -> list[str]:
        return self.mp_avail_filter()

    @hookimpl
    def mp_filter_pipeline_step(self, image: Image.Image, plugin_filter: str, target: ProcessingTarget) -> Image.Image | None:
        # Resolve filter name.
        filter_name = self.deunify(plugin_filter)
        if not filter_name:
            return None

        # Extract facial landmarks.
        image_np = np.asarray(image)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_np)
        detection_result = self._face_landmarker.detect(mp_image)

        # Debug - draw landmarks on image
        image_data = np.asarray(image)
        image_data = self._draw_landmarks_on_image(image_data, detection_result)

        # Convert back to PIL Image.
        image_out = Image.fromarray(image_data)
        return image_out

    @classmethod
    def _draw_landmarks_on_image(cls, rgb_image, detection_result):
        face_landmarks_list = detection_result.face_landmarks
        annotated_image = np.copy(rgb_image)

        # Loop through the detected faces to visualize.
        for idx in range(len(face_landmarks_list)):
            face_landmarks = face_landmarks_list[idx]

            # Draw tesselation connections using MediaPipe's built-in drawing utilities
            drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style(),
            )

            # Draw face contours
            drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style(),
            )

            # Draw left iris
            drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
                landmark_drawing_spec=None,
                connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style(),
            )

            # Draw right iris
            drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
                landmark_drawing_spec=None,
                connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style(),
            )

        return annotated_image
