import logging

import numpy as np
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections

logger = logging.getLogger(__name__)

####################################################################################################


def indices_from_connections(connections: list[FaceLandmarksConnections.Connection]) -> np.ndarray:
    return np.array([i.start for i in connections], dtype=np.int32)


def edges_from_connections(connections: list[FaceLandmarksConnections.Connection]) -> np.ndarray:
    return np.array([[i.start, i.end] for i in connections], dtype=np.int32)


####################################################################################################

LIPS_TRIANGLES = np.array(
    [
        [191, 40, 185],
        [61, 78, 185],
        [191, 185, 78],
        [191, 78, 95],
        [146, 78, 61],
        [191, 80, 40],
        [81, 37, 39],
        [81, 80, 178],
        [39, 80, 81],
        [37, 81, 82],
        [88, 80, 191],
        [14, 13, 82],
        [40, 80, 39],
        [87, 82, 81],
        [91, 88, 95],
        [88, 191, 95],
        [146, 91, 95],
        [181, 88, 91],
        [181, 178, 88],
        [78, 146, 95],
        [84, 87, 178],
        [88, 178, 80],
        [84, 17, 87],
        [14, 87, 17],
        [317, 14, 17],
        [81, 178, 87],
        [181, 84, 178],
        [87, 14, 82],
        [0, 37, 82],
        [312, 267, 0],
        [13, 317, 312],
        [0, 13, 312],
        [267, 312, 311],
        [312, 402, 311],
        [311, 269, 267],
        [82, 13, 0],
        [310, 270, 269],
        [310, 415, 270],
        [409, 270, 415],
        [308, 409, 415],
        [310, 311, 402],
        [311, 310, 269],
        [310, 318, 415],
        [405, 318, 402],
        [310, 402, 318],
        [317, 314, 402],
        [405, 402, 314],
        [317, 17, 314],
        [405, 321, 318],
        [312, 317, 402],
        [375, 291, 308],
        [409, 308, 291],
        [321, 375, 324],
        [308, 324, 375],
        [318, 321, 324],
        [415, 318, 324],
        [308, 415, 324],
        [13, 14, 317],
    ],
    dtype=np.int32,
)

LEFT_EYE_TRIANGLES = np.array(
    [
        [398, 362, 382],
        [381, 384, 398],
        [384, 380, 385],
        [398, 382, 381],
        [384, 381, 380],
        [380, 374, 385],
        [374, 386, 385],
        [387, 386, 373],
        [390, 388, 387],
        [388, 249, 466],
        [390, 387, 373],
        [388, 390, 249],
        [466, 249, 263],
        [374, 373, 386],
    ],
    dtype=np.int32,
)

RIGHT_EYE_TRIANGLES = np.array(
    [
        [161, 246, 7],
        [160, 161, 163],
        [159, 160, 144],
        [7, 246, 33],
        [161, 7, 163],
        [160, 163, 144],
        [144, 145, 159],
        [157, 158, 153],
        [154, 173, 157],
        [173, 155, 133],
        [153, 158, 145],
        [173, 154, 155],
        [153, 154, 157],
        [159, 145, 158],
    ],
    dtype=np.int32,
)

FACE_TRIANGLES = indices_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION).reshape(-1, 3)
"""Fixed triangulation of the face mesh, as defined by MediaPipe's connection list."""

MESH_TRIANGLES = np.concatenate(
    [FACE_TRIANGLES, LIPS_TRIANGLES, LEFT_EYE_TRIANGLES, RIGHT_EYE_TRIANGLES],
    axis=0,
)
"""Full triangulation of the face mesh, including additional triangles for the lips and eyes to ensure complete coverage of facial features."""


####################################################################################################

FACE_OVAL_EDGES = edges_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL)
"""Indices of the face oval edges, which define the outer contour of the face."""

####################################################################################################

FACE_OVAL_INDICES = indices_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL)
"""Indices of the face oval landmarks, which define the outer contour of the face."""

LIPS_INDICES = indices_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_LIPS)
"""Indices of the lip landmarks, which define the shape of the lips."""

LEFT_EYE_INDICES = indices_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE)
"""Indices of the left eye landmarks, which define the shape of the left eye."""

LEFT_EYEBROW_INDICES = indices_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW)
"""Indices of the left eyebrow landmarks, which define the shape of the left eyebrow."""

RIGHT_EYE_INDICES = indices_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE)
"""Indices of the right eye landmarks, which define the shape of the right eye."""

RIGHT_EYEBROW_INDICES = indices_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW)
"""Indices of the right eyebrow landmarks, which define the shape of the right eyebrow."""

NOSE_INDICES = indices_from_connections(FaceLandmarksConnections.FACE_LANDMARKS_NOSE)
"""Indices of the nose landmarks, which define the shape of the nose."""
