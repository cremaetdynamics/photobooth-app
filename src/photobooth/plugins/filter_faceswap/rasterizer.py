import logging

import numpy as np
import pygfx as gfx
from rendercanvas.offscreen import OffscreenRenderCanvas

logger = logging.getLogger(__name__)


class Rasterizer:
    def __init__(self):
        self._camera: gfx.OrthographicCamera | None = None
        self._canvas: OffscreenRenderCanvas | None = None
        self._renderer: gfx.renderers.WgpuRenderer | None = None
        self._scene: gfx.Scene | None = None

    def rasterize(
        self,
        texture: np.ndarray,
        vertices: np.ndarray,
        texcoords: np.ndarray,
        triangles: np.ndarray,
        vertex_colors: np.ndarray,
        output_size: tuple[int, int],
    ) -> np.ndarray:
        # Ensure resources are initialized and sized correctly.
        width, height = output_size
        self._ensure_resources(width, height)

        # Build texture, geometry, and material for the mesh.
        tex = self._build_texture(texture)
        geometry = self._build_geometry(vertices, triangles, texcoords, vertex_colors)
        material = gfx.MeshBasicMaterial(map=tex)
        return self._render_mesh(geometry, material)

    def _ensure_resources(self, width: int, height: int):
        # Initialize the canvas and related resources if they don't exist.
        if self._canvas is None:
            self._canvas = OffscreenRenderCanvas(size=(width, height), pixel_ratio=1)
            self._renderer = gfx.renderers.WgpuRenderer(self._canvas)
            self._scene = gfx.Scene()
            self._camera = gfx.OrthographicCamera(width, height)
        # Otherwise, update the canvas size if it doesn't match the requested output size.
        elif self._canvas.get_physical_size() != (width, height):
            self._canvas.set_physical_size(width, height)
            self._canvas.set_pixel_ratio(1)

        # Update camera parameters to match the new canvas size.
        camera = self._camera
        assert camera is not None
        camera.width = width
        camera.height = height
        camera.local.position = (width / 2, height / 2, 0)

    def _render_mesh(
        self,
        geometry: gfx.Geometry,
        material: gfx.MeshBasicMaterial,
    ) -> np.ndarray:
        renderer = self._renderer
        scene = self._scene
        camera = self._camera
        canvas = self._canvas
        assert renderer is not None
        assert scene is not None
        assert camera is not None
        assert canvas is not None

        # Setup scene.
        scene.clear()
        scene.add(gfx.Mesh(geometry, material))

        # Perform rendering and read back the resulting image data.
        def draw_handler():
            renderer.clear(all=True)
            renderer.render(scene, camera)

        canvas.request_draw(draw_handler)
        return np.asarray(canvas.draw())

    @staticmethod
    def _build_texture(data: np.ndarray) -> gfx.Texture:
        # Determine if normalization is needed based on the data type.
        requires_normalization = not np.issubdtype(data.dtype, np.floating)

        # Cast the image to float32 and normalize if necessary.
        data = data.astype(np.float32)
        if requires_normalization:
            data /= 255.0

        # Ensure the texture has 4 channels (RGBA) for consistent rendering.
        # If the input is grayscale (H, W) or single-channel (H, W, 1), expand to RGBA by
        # replicating channels and adding alpha.
        # If the input has 3 channels (H, W, 3), add an alpha channel.
        if data.ndim == 2:
            data = data[..., :]
        if data.shape[2] == 1:
            data = np.concatenate([data, data, data, np.ones_like(data)], axis=-1)
        elif data.shape[2] == 3:
            alpha = np.ones((*data.shape[0:2], 1), dtype=np.float32)
            data = np.concatenate([data, alpha], axis=-1)
        return gfx.Texture(data, dim=2)

    def _build_geometry(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        texcoords: np.ndarray,
        colors: np.ndarray,
    ) -> gfx.Geometry:
        # Retrieve render target size.
        assert self._canvas is not None
        _, height = self._canvas.get_physical_size()

        # Ensure correct data types and shapes.
        vertices = np.asarray(vertices, np.float32)
        triangles = np.asarray(triangles, np.uint32)
        texcoords = np.asarray(texcoords, np.float32)
        colors = np.asarray(colors, np.float32)

        # Ensure consistent sizes between vertices and texcoords.
        if vertices.shape[0] != texcoords.shape[0]:
            raise ValueError("Number of vertices and texcoords must match")
        if vertices.shape[0] != colors.shape[0]:
            raise ValueError("Number of vertices and vertex colors must match")
        if vertices.shape[1] not in [2, 3]:
            raise ValueError("Vertices must be 2D or 3D coordinates")
        if triangles.shape[1] != 3:
            raise ValueError("Triangles must be defined as triplets of vertex indices")
        if texcoords.shape[1] != 2:
            raise ValueError("Texcoords must be 2D (u, v) coordinates")
        if colors.shape[1] != 4:
            raise ValueError("Vertex colors must be RGBA with 4 channels")

        # Allocate copy of vertices to modify for rendering, since we may need to transform them
        # (e.g., flip Y axis). Transform into the appropriate coordinate system.
        vertices = np.copy(vertices)
        vertices[:, 1] = height - 1 - vertices[:, 1]

        # Add extra zero-th dimension if 2D positions were given.
        if vertices.shape[1] == 2:
            vertices = np.hstack([vertices, np.zeros((vertices.shape[0], 1), dtype=np.float32)])

        # Build geometry kwargs; conditionally include colors if provided.
        geometry_kwargs: dict = dict(
            positions=vertices,
            texcoords=texcoords,
            indices=triangles,
            colors=colors,
        )

        # Create geometry with positions, texcoords, and triangle indices.
        return gfx.Geometry(**geometry_kwargs)

    def close(self):
        if self._canvas is not None:
            self._canvas.close()
            self._canvas = None
            self._renderer = None
            self._scene = None
            self._camera = None
