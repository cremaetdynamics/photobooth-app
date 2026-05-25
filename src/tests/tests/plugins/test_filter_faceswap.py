import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

from photobooth.plugins.filter_faceswap.filter_faceswap import FilterFaceswap
from photobooth.services.mediaprocessing.types import ProcessingTarget

if __name__ == "__main__":
    # For testing purposes, run the plugin on a sample image.
    plugin = FilterFaceswap()
    input_image = Image.open(r"C:\Dev\Personal\Photobooth\photobooth-app\media\camera_original\20260526-145643-874861.jpg")
    output_image_1 = plugin.mp_filter_pipeline_step(input_image, "FilterFaceswap.mr_bean", ProcessingTarget.PREVIEW)
    output_image_2 = plugin.mp_filter_pipeline_step(input_image, "FilterFaceswap.mr_bean", ProcessingTarget.STREAM)
    output_image_3 = plugin.mp_filter_pipeline_step(input_image, "FilterFaceswap.mr_bean", ProcessingTarget.STILL)

    for output_image in [output_image_1, output_image_2, output_image_3]:
        plt.figure()
        ax = plt.subplot(1, 2, 1)
        ax.set_title("Input Image")
        ax.imshow(np.asarray(input_image))
        ax.axis("off")
        ax = plt.subplot(1, 2, 2)
        ax.set_title("Output Image")
        ax.imshow(np.asarray(output_image))
        ax.axis("off")
        plt.show()

    # if output_image:
    #    output_image.save("sample_output.jpg")
