import logging

import mediapipe as mp
import numpy as np
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
from PIL import Image

from .. import hookimpl
from ..base_plugin import BaseFilter
from .config import FilterFaceswapConfig

logger = logging.getLogger(__name__)

from pathlib import Path

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class FilterFaceswap(BaseFilter[FilterFaceswapConfig]):
    def __init__(self):
        super().__init__()

        path_to_model = Path(__file__).parent.resolve() / "assets" / "face_landmarker.task"
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path_to_model)),
            running_mode=VisionRunningMode.IMAGE,
        )

        self._config: FilterFaceswapConfig = FilterFaceswapConfig()
        self._face_landmarker = FaceLandmarker.create_from_options(options)

    @hookimpl
    def mp_avail_filter(self) -> list[str]:
        return list(sorted(self.unify(f) for f in ["test"]))

    @hookimpl
    def mp_userselectable_filter(self) -> list[str]:
        return self.mp_avail_filter()

    @hookimpl
    def mp_filter_pipeline_step(self, image: Image.Image, plugin_filter: str, preview: bool) -> Image.Image | None:
        # Resolve filter name.
        filter_name = self.deunify(plugin_filter)
        if not filter_name:
            return None

        # Extract facial landmarks.
        image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(image))
        detection_result = self._face_landmarker.detect(image_mp)

        # Debug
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

            # Draw the face landmarks.
            face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
            face_landmarks_proto.landmark.extend(
                [landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks]
            )

            solutions.drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks_proto,
                connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style(),
            )
            solutions.drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks_proto,
                connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_contours_style(),
            )
            solutions.drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks_proto,
                connections=mp.solutions.face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_iris_connections_style(),
            )

        return annotated_image
