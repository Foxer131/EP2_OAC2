from skimage.transform import resize
from skimage.io import imread

def resize_image(image, new_shape):
    return resize(image, new_shape, anti_aliasing=True)

def open_image(path):
    return imread(path)