from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles, drawing_utils
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarker, FaceLandmarkerOptions, FaceLandmarkerResult
from PIL import Image

from ...services.mediaprocessing.types import ProcessingTarget
from .. import hookimpl
from ..base_plugin import BaseFilter
from .config import FaceswapTargetImage, FilterFaceswapConfig
from .rasterizer import Rasterizer
from .topology import FACE_OVAL_INDICES, MESH_TRIANGLES

logger = logging.getLogger(__name__)


####################################################################################################


@dataclass
class FaceswapPrecomputedTarget:
    """Defines a precomputed target for face swapping, containing all necessary data extracted from
    the target image, including pre-rendered thumbnails and face oval visualizations for the
    live stream preview."""

    target: FaceswapTargetImage
    """Configuration of the target image, including name and path."""
    image: Image.Image
    """The target image (PIL)."""
    image_np: np.ndarray
    """The target image data as a numpy array (RGB)."""
    image_overlay_np: np.ndarray
    """Image with color-coded face oval contours drawn on it. Used as a corner overlay in the live
    stream (STREAM) preview, so users can see which targetface each source face maps to based on
    matching colors."""
    faces: DetectedFaces
    """The detected faces in the target image, including their landmark points and centroids."""


@dataclass
class DetectedFaces:
    """Defines the detected faces in an image, including their landmark points and centroids, which are used for face swapping."""

    points: list[np.ndarray]
    """List of point clouds for each detected face, where each point cloud is an array of shape (num_landmarks, 3) containing the (x, y, z) coordinates of the landmarks normalized to [0, 1]."""
    centroids: list[np.ndarray]
    """List of centroids for each detected face, where each centroid is an array of shape (3,) containing the (x, y, z) coordinates of the centroid normalized to [0, 1]."""


####################################################################################################


class FilterFaceswap(BaseFilter[FilterFaceswapConfig]):
    def __init__(self):
        super().__init__()

        # Parse configuration.
        self._config: FilterFaceswapConfig = FilterFaceswapConfig()

        # Initialize backing model.
        path_to_model = Path(__file__).parent.resolve() / "assets" / "face_landmarker.task"
        base_options = python.BaseOptions(model_asset_path=str(path_to_model))
        options = FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            output_face_blendshapes=False,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            num_faces=self._config.settings.num_faces,
        )
        self._face_landmarker = FaceLandmarker.create_from_options(options)

        # Initialize rasterizer and precompute all target data for the current configuration.
        self._rasterizer = Rasterizer()
        self._precompute_targets()

    @hookimpl
    def mp_avail_filter(self) -> list[str]:
        return list(sorted(self.unify(tgt.target.key) for tgt in self._targets))

    @hookimpl
    def mp_userselectable_filter(self) -> list[str]:
        return self.mp_avail_filter()

    @hookimpl
    def mp_filter_pipeline_step(self, image: Image.Image, plugin_filter: str, target: ProcessingTarget) -> Image.Image | None:
        """Run the faceswap filter pipeline on the given input image.

        Behaviour depends on ``ProcessingTarget``:

        - **PREVIEW**: Returns the target image directly for fast gallery browsing.
        - **STREAM**: Detects faces in the source, draws color-coded face oval contours so the user
          can see which faces were found, and overlays the target thumbnail (with matching face
          ovals) in the top-right corner.
        - **STILL**: Performs the full face swap (detect -> map -> rasterize -> composite), then
          overlays the plain target thumbnail in the top-right corner as a reference.

        Args:
            image: Input PIL image (RGB).
            plugin_filter: Uniquified filter name string.
            target: Processing target indicating the context (PREVIEW / STREAM / STILL).

        Returns:
            A PIL Image with the filter applied, or ``None`` if the filter name is unknown.
        """
        # Resolve filter name.
        filter_name = self.deunify(plugin_filter)
        if not filter_name:
            return None

        # Try find the corresponding precomputed target.
        precomputed_target = None
        for candidate_target in self._targets:
            if filter_name == candidate_target.target.key:
                precomputed_target = candidate_target
                break

        if not precomputed_target:
            logger.warning(f"Received filter pipeline step for filter {filter_name} which does not correspond to any precomputed target, skipping.")
            return image

        # If we're currently previewing the filter, return the target image for faster feedback and
        # filter gallery browsing experience.
        if target == ProcessingTarget.PREVIEW:
            return precomputed_target.image

        # Extract source and destination image datas.
        src_image_np = np.asarray(image)
        dst_image_np = precomputed_target.image_np
        src_height, src_width = src_image_np.shape[:2]
        dst_height, dst_width = dst_image_np.shape[:2]

        # Extract facial landmarks from source image.
        # Note that at this point, the destination image has already been precomputed.
        src_faces = self._detect_faces(src_image_np)
        if not src_faces:
            logger.warning("No faces detected in source image, skipping face swap.")
            return image

        # Find mapping between source and destination faces by nearest centroid.
        dst_faces = precomputed_target.faces
        src_to_dst_face_map = self._map_source_faces_to_destination(src_faces, dst_faces)

        # STREAM: Live camera preview with face oval visualization.
        if target == ProcessingTarget.STREAM:
            out_image_np = np.copy(src_image_np)
            out_image_np = self._draw_face_ovals(out_image_np, src_faces, index_map=src_to_dst_face_map)

            # Overlay the target thumbnail (with its own face ovals) in the top-right corner.
            thumbnail = precomputed_target.image_overlay_np
            self._overlay_thumbnail(out_image_np, thumbnail, mirror=True)

            return Image.fromarray(out_image_np)

        # STILL: full face-swap pipeline
        # Allocate result image (copy of destination/target).
        out_image_np = np.copy(dst_image_np)

        # Extract relevant data for rasterization.
        for src_idx, dst_idx in enumerate(src_to_dst_face_map):
            # No face assigned, skip.
            if dst_idx == -1:
                continue

            # Extract corresponding source and destination face landmarks.
            src_points = src_faces.points[src_idx]
            dst_points = dst_faces.points[dst_idx]

            # Compute source vertex normals (3D) from raw source landmarks.
            src_normals = self._compute_vertex_normals(src_points, MESH_TRIANGLES)

            # Compute weights for each landmark point to be used in the alignment step.
            # Higher weights will cause the alignment to prioritize matching those points more closely.
            if self._config.settings.alignment_mode == "oval":
                weights = np.zeros(src_points.shape[0])
                weights[FACE_OVAL_INDICES] = 1.0
            else:
                weights = np.ones(src_points.shape[0])

            # Find transformation from src to dst points by finding the affine transformation that
            # maps src points to dst points in a least squares sense.
            mean_src_points = np.average(src_points, axis=0, weights=weights)
            mean_dst_points = np.average(dst_points, axis=0, weights=weights)
            src_points_centered = src_points - mean_src_points
            dst_points_centered = dst_points - mean_dst_points

            # Solve for affine transformation matrix using least squares.
            sqrt_weights = np.sqrt(weights)
            src_points_centered_weighted = src_points_centered * sqrt_weights[:, None]
            dst_points_centered_weighted = dst_points_centered * sqrt_weights[:, None]
            transform_matrix, _, _, _ = np.linalg.lstsq(src_points_centered_weighted, dst_points_centered_weighted, rcond=None)
            tgt_points = np.array([transform_matrix.T @ p for p in src_points_centered]) + mean_dst_points

            # Find coordinates in pixels.
            src_points_px = src_points[:, :2] * [src_width, src_height]
            tgt_points_px = tgt_points[:, :2] * [dst_width, dst_height]

            # Compute AABB of the face in both images to determine the region of interest
            # for rasterization. Offset by half pixel to round outwards, and clamp to image bounds.
            padding = 20
            src_rect_min = np.maximum(np.min(src_points_px, axis=0) - 0.5 - padding, 0)
            src_rect_max = np.minimum(np.max(src_points_px, axis=0) + 0.5 + padding, [src_width - 1, src_height - 1])
            src_rect_min = src_rect_min.astype(int)
            src_rect_max = src_rect_max.astype(int)
            src_rect_size = 1 + src_rect_max - src_rect_min

            tgt_rect_min = np.maximum(np.min(tgt_points_px, axis=0) - 0.5 - padding, 0)
            tgt_rect_max = np.minimum(np.max(tgt_points_px, axis=0) + 0.5 + padding, [dst_width - 1, dst_height - 1])
            tgt_rect_min = tgt_rect_min.astype(int)
            tgt_rect_max = tgt_rect_max.astype(int)
            tgt_size = 1 + tgt_rect_max - tgt_rect_min
            tgt_center = tgt_rect_min + tgt_size // 2

            # Extract subregion of interest and rasterize it to the destination size.
            src_rect_texcoords = (src_points_px[:, :2] - src_rect_min) / src_rect_size
            src_rect_image_np = src_image_np[src_rect_min[1] : src_rect_max[1] + 1, src_rect_min[0] : src_rect_max[0] + 1]
            tgt_rect_points_px = tgt_points_px - tgt_rect_min

            # HACK: uncomment here to generate missing triangulation for lips and eyes regions,
            # which is not included in Mediapipe's default tesselation.
            # self._generate_missing_topology(dst_points_px)

            # Append depth to target points for rasterization, since the rasterizer expects 3D vertices.
            tgt_rect_points_px = np.hstack([tgt_rect_points_px, tgt_points[:, 2, None]])

            # Build RGBA vertex colors (white RGB + alpha)
            # Compute per-vertex alpha values based on the angle between vertex normals and the
            # view direction, to avoid artifacts from rasterizing occluded regions.
            def linear_remap(value: np.ndarray, from_min: float, from_max: float, to_min: float, to_max: float) -> np.ndarray:
                t = np.clip((value - from_min) / (from_max - from_min), 0.0, 1.0)
                return (1 - t) * to_min + t * to_max

            cutoff_angle_cos = np.cos(np.radians(self._config.settings.mask_cutoff_angle))
            src_vertex_colors = np.full((src_points.shape[0], 4), 1.0, dtype=np.float32)
            src_vertex_colors[:, 3] = linear_remap(-src_normals[:, 2], 0, cutoff_angle_cos, 0.0, 1.0)

            # Rasterize onto destination subrect using the extracted points and fixed triangulation.
            tgt_rect_data = self._rasterizer.rasterize(
                texture=src_rect_image_np,
                vertices=tgt_rect_points_px,
                texcoords=src_rect_texcoords,
                triangles=MESH_TRIANGLES,
                output_size=tuple(tgt_size),
                vertex_colors=src_vertex_colors,
            )

            # Decompose into color and alpha.
            tgt_rect_rgb = tgt_rect_data[:, :, :3]
            tgt_rect_mask = tgt_rect_data[:, :, 3] / 255.0

            # Crop the equivalent region from the destination image to read its colors
            out_rect_rgb = out_image_np[tgt_rect_min[1] : tgt_rect_max[1] + 1, tgt_rect_min[0] : tgt_rect_max[0] + 1, :3]

            # Improvement 1: Mask feathering and shrinking
            if self._config.settings.blur_mask:
                mask_uint8 = (tgt_rect_mask * 255).astype(np.uint8)

                # 1. Slightly erode (shrink) the mask to hide hard edges
                kernel = np.ones((5, 5), np.uint8)
                mask_eroded = cv2.erode(mask_uint8, kernel, iterations=1)

                # 2. Gaussian Blur produces more organic edges than a simple blur
                mask_blurred = cv2.GaussianBlur(mask_eroded, (21, 21), 0)
                tgt_rect_mask = mask_blurred / 255.0

            # Improvement 2: Color Transfer (Reinhard Method in LAB color space)
            if self._config.settings.color_match:
                # Convert source region to LAB color space
                src_lab = cv2.cvtColor(tgt_rect_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

                # Smooth destination stats to avoid highlight/shadow bias.
                # Blurring the destination ROI gives us an average "skin tone" without
                # harsh specular highlights or deep local shadows skewing the math.
                out_rect_rgb_blurred = cv2.GaussianBlur(out_rect_rgb, (31, 31), 0)
                dst_lab = cv2.cvtColor(out_rect_rgb_blurred, cv2.COLOR_RGB2LAB).astype(np.float32)

                # Use the mask to compute statistics ONLY on the skin, ignoring the bounding box background
                mask_for_stats = (tgt_rect_mask * 255).astype(np.uint8)

                # Calculate the mean and standard deviation of the source and destination faces
                mean_src, std_src = cv2.meanStdDev(src_lab, mask=mask_for_stats)
                mean_dst, std_dst = cv2.meanStdDev(dst_lab, mask=mask_for_stats)

                # Flatten to 1D arrays for broadcasting.
                mean_src = mean_src.flatten()
                mean_dst = mean_dst.flatten()
                std_src = std_src.flatten()
                std_dst = std_dst.flatten()

                # Avoid division by zero in case a region is completely flat
                std_src[std_src == 0] = 1e-5

                # Apply the transformation channel by channel.
                transfer_lab = (src_lab - mean_src) * (std_dst / std_src) + mean_dst

                # Blend the luminance channel partially (33%) and color channels fully (100%)
                for channel, transfer_weight in enumerate([0.33, 1.0, 1.0]):
                    transfer_lab[..., channel] = (1 - transfer_weight) * src_lab[..., channel] + transfer_weight * transfer_lab[..., channel]

                # Clip valid values and convert back to RGB
                transfer_lab = np.clip(transfer_lab, 0, 255).astype(np.uint8)
                tgt_rect_rgb = cv2.cvtColor(transfer_lab, cv2.COLOR_LAB2RGB)

            # Composite the rasterized face onto the destination image.
            if not self._config.settings.advanced_blending:
                # Simple composition based on simple blending.
                tgt_rect_alpha = tgt_rect_mask[..., None]
                out_rect_rgb[:] = tgt_rect_rgb * tgt_rect_alpha + out_rect_rgb * (1 - tgt_rect_alpha)

            else:
                # Advanced composition based on Poisson image editing (seamless cloning in OpenCV).
                # Safety check: seamlessClone crashes if the mask is 100% empty
                mask_clone = (tgt_rect_mask * 255).astype(np.uint8)
                if cv2.countNonZero(mask_clone) > 0:
                    out_image_np = cv2.seamlessClone(
                        tgt_rect_rgb,
                        out_image_np,
                        mask_clone,
                        tgt_center,
                        cv2.NORMAL_CLONE,
                    )

        # Overlay the plain target thumbnail in the top-right corner as a reference
        # image so the user can see which target was used for the swap.
        thumbnail = precomputed_target.image_np
        self._overlay_thumbnail(out_image_np, thumbnail)

        return Image.fromarray(out_image_np)

    @staticmethod
    def _compute_vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        # Extract vertex positions and triangle indices, ensuring correct data types.
        v0 = vertices[triangles[:, 0]]
        v1 = vertices[triangles[:, 1]]
        v2 = vertices[triangles[:, 2]]

        # Compute per-face normals.
        edge1 = v1 - v0
        edge2 = v2 - v0
        face_normals = np.cross(edge1, edge2)

        # Compute per-vertex weighted normals.
        num_vertices = vertices.shape[0]
        weighted_normals = np.zeros((num_vertices, 3), dtype=np.float32)
        weighted_normals[triangles[:, 0]] += face_normals
        weighted_normals[triangles[:, 1]] += face_normals
        weighted_normals[triangles[:, 2]] += face_normals

        # Normalize to obtain unit normals.
        norms = 1e-10 + np.linalg.norm(weighted_normals, axis=1, keepdims=True)
        normals = weighted_normals / norms
        return normals.astype(np.float32)

    def _precompute_targets(self) -> None:
        """Precompute all target images by running face landmark detection and extracting all data
        needed for fast filter execution. This includes face landmarks, rasterization data, thumbnail
        images for the corner overlay, and face oval visualizations for the stream preview.

        Precomputation means the per-frame filter step only needs to detect faces on the source
        image and run the rasterizer, without reloading or re-processing the target image."""

        self._targets: list[FaceswapPrecomputedTarget] = []

        for target in self._config.targets:
            # Try load the target image.
            try:
                image = Image.open(target.image)
            except Exception as e:
                logger.error(f"Failed to load target image {target.image} for faceswap target {target.name}: {e}")
                continue

            # Extract image data.
            image_np = np.asarray(image)
            detected_faces = self._detect_faces(image_np)
            if not detected_faces:
                logger.warning(f"No faces detected in target image {target.image} for faceswap target {target.name}, skipping.")
                continue

            # Precompute image with face oval contours for the STREAM corner overlay.
            image_overlay_np = self._draw_face_ovals(np.copy(image_np), detected_faces)

            # Store precomputed data in the config for later use in the filter step.
            precomputed_target = FaceswapPrecomputedTarget(
                target=target,
                image=image,
                image_np=image_np,
                image_overlay_np=image_overlay_np,
                faces=detected_faces,
            )
            self._targets.append(precomputed_target)

        logger.info(f"Precomputed {len(self._targets)}/{len(self._config.targets)} faceswap targets based on the current configuration.")

    def _overlay_thumbnail(self, output_image: np.ndarray, thumbnail: np.ndarray, mirror: bool = False) -> None:
        # Retrieve output image dimensions.
        image_height, image_width = output_image.shape[:2]

        # Compute cropped image dimensions after embedding the image frame.
        output_width, output_height = self._config.settings.output_dimensions
        output_aspect = output_width / output_height
        image_aspect = image_width / image_height
        if output_aspect <= image_aspect:
            output_image_width = int(image_height * output_aspect)
            output_image_height = int(image_height)
        else:
            output_image_width = int(image_width)
            output_image_height = int(image_width / output_aspect)

        # Generate thumbnail from the given image.
        thumbnail = self._generate_thumbnail((output_image_width, output_image_height), thumbnail)

        # Compute thumbnail position in the top-right corner with margin.
        thumb_height, thumb_width = thumbnail.shape[:2]
        thumb_margin = int(image_width * self._config.settings.thumbnail_margin)
        thumb_margin_x = thumb_margin + (image_width - output_image_width) // 2
        thumb_margin_y = thumb_margin + (image_height - output_image_height) // 2

        thumb_x = thumb_margin_x if mirror else int(image_width - thumb_width - thumb_margin_x)
        thumb_y = int(thumb_margin_y)

        # Validate range of thumbnail position to ensure it fits within the output image bounds.
        thumb_position_oob = not (0 <= thumb_x < image_width and 0 <= thumb_y < image_height)
        thumb_size_oob = thumb_x + thumb_width > image_width or thumb_y + thumb_height > image_height

        if thumb_position_oob:
            raise ValueError(
                f"Computed thumbnail position (x={thumb_x}, y={thumb_y}) is out of bounds for output image dimensions (width={image_width}, height={image_height}). Please check the thumbnail size and margin configuration."
            )
        if thumb_size_oob:
            raise ValueError(
                f"Thumbnail with dimensions (width={thumb_width}, height={thumb_height}) at position (x={thumb_x}, y={thumb_y}) exceeds output image bounds (width={image_width}, height={image_height}). Please check the thumbnail size and margin configuration."
            )

        # Overlay it onto the output image.
        output_image[thumb_y : thumb_y + thumb_height, thumb_x : thumb_x + thumb_width] = thumbnail

    def _generate_thumbnail(self, output_size: tuple[int, int], image: np.ndarray, hq: bool = False) -> np.ndarray:
        # Retrieve image dimensions.
        output_width, output_height = output_size
        image_height, image_width = image.shape[:2]

        # Compute thumbnail size based on the configured fraction of the output image size,
        # while maintaining aspect ratio.
        max_thumb_width = int(output_width * self._config.settings.thumbnail_size)
        max_thumb_height = int(output_height * self._config.settings.thumbnail_size)
        scale = min(max_thumb_width / image_width, max_thumb_height / image_height)
        thumbnail_width = int(image_width * scale)
        thumbnail_height = int(image_height * scale)

        # Resize the image to create the thumbnail.
        mode = cv2.INTER_AREA if hq else cv2.INTER_LINEAR
        thumbnail = cv2.resize(image, (thumbnail_width, thumbnail_height), interpolation=mode)
        return thumbnail

    def _draw_face_ovals(self, image: np.ndarray, faces: DetectedFaces, index_map: np.ndarray | None = None, thickness: int = 2) -> np.ndarray:
        """Draw color-coded face oval contours onto a copy of the given image.

        Each detected face gets its oval outline drawn using the edges defined in
        ``FACE_OVAL_EDGES``. The color is assigned by face index using the ``_FACE_OVAL_COLORS``
        palette with cyclic indexing, so the same face index always gets the same color across
        the source and target images.

        Args:
            image: Input RGB image as a numpy array (H, W, 3).
            faces: Detected faces with landmark points normalized to [0, 1].

        Returns:
            A new RGB numpy array with the oval contours drawn.
        """
        height, width = image.shape[:2]

        # Retrieve configuration parameters for the face oval visualization.
        color_palette = self._config.settings.overlay_colors
        transparency = self._config.settings.overlay_opacity

        # Gather all face oval polylines and their corresponding colors first, then draw them all at once.
        faces_colors: list[tuple[int, int, int]] = []
        faces_polylines: list[np.ndarray] = []

        for face_idx, points in enumerate(faces.points):
            # Determine color index for this face. If an index map is provided, use it to find the
            # corresponding target face index for this source face index, and use that for color
            # assignment.
            color_idx = index_map[face_idx] if index_map is not None else face_idx

            # If color is not assigned, skip drawing the oval for this face.
            if color_idx == -1:
                continue

            # Draw each edge segment of the face oval as an individual line.
            faces_colors.append(color_palette[color_idx % len(color_palette)].as_rgb_tuple()[:3])
            faces_polylines.append((points[FACE_OVAL_INDICES][:, :2] * [width, height]).astype(int))

        overlay = image.copy()
        for color, polyline in zip(faces_colors, faces_polylines, strict=True):
            cv2.fillPoly(overlay, [polyline], color=color)

        cv2.addWeighted(overlay, transparency, image, 1 - transparency, 0, dst=image)
        for color, polyline in zip(faces_colors, faces_polylines, strict=True):
            cv2.polylines(image, [polyline], isClosed=True, color=color, thickness=thickness)

        return image

    def _detect_faces(self, image_np: np.ndarray) -> DetectedFaces | None:
        """Detect faces in the given image and return the detection result."""

        # Run face landmark detection on the input image.
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_np)
        result: FaceLandmarkerResult = self._face_landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        # Extract point cloud and centroids for each detected face.
        face_points = [np.array([(lm.x, lm.y, lm.z) for lm in face]) for face in result.face_landmarks]
        face_centroids = [np.mean(points, axis=0) for points in face_points]
        return DetectedFaces(points=face_points, centroids=face_centroids)

    def _map_source_faces_to_destination(self, src_faces: DetectedFaces, dst_faces: DetectedFaces) -> np.ndarray:
        """Find mapping between source and destination faces by nearest centroid. Returns a list
        where the i-th element is the index of the destination face corresponding to the i-th source
        face, or -1 if no destination face is assigned to that source face."""

        available_dst_faces = np.full(len(dst_faces.centroids), True)
        src_to_dst_face_map = np.full(len(src_faces.centroids), -1, dtype=int)

        for src_idx, src_centroid in enumerate(src_faces.centroids):
            distances = np.linalg.norm((dst_faces.centroids - src_centroid)[:, :2], axis=1)
            distances[~available_dst_faces] = np.inf
            dst_idx = np.argmin(distances)
            if distances[dst_idx] == np.inf:
                logger.warning(f"No available destination face for source face {src_idx}, skipping.")
                continue

            src_to_dst_face_map[src_idx] = dst_idx
            available_dst_faces[dst_idx] = False

        return src_to_dst_face_map

    @classmethod
    def _draw_landmarks_on_image(cls, rgb_image, detection_result) -> np.ndarray:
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

    def _generate_missing_topology(self, dst_points_px: np.ndarray) -> None:
        """Generate missing triangulation for lips and eyes regions."""
        import triangle as tr
        from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections

        landmarks_mapping = {
            "LIPS": FaceLandmarksConnections.FACE_LANDMARKS_LIPS,
            "LEFT_EYE": FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE,
            "RIGHT_EYE": FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE,
        }

        with open("missing_topology.py", "w") as f:
            for kind, connections in landmarks_mapping.items():
                segments = np.array([[i.start, i.end] for i in connections], dtype=np.int32)
                indices = np.unique(segments.reshape(-1))
                index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(indices)}
                remapped_segments = np.array([[index_map[a], index_map[b]] for a, b in segments])
                dst_subset = dst_points_px[indices, :2]
                geometry = {"vertices": dst_subset, "segments": remapped_segments}
                mesh = tr.triangulate(geometry, "pS0")

                f.write(f"{kind}_TRIANGLES = np.array([\n")
                for a, b, c in mesh["triangles"]:
                    f.write(f"    [{indices[a]}, {indices[b]}, {indices[c]}],\n")
                f.write("], dtype=np.int32)\n")
