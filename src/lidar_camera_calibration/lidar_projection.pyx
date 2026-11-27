import numpy as np
cimport numpy as cnp
cimport cython

@cython.boundscheck(False)
@cython.wraparound(False)
def lidar_point_to_image(cnp.int32_t[:, :] points, int H, int W, double focal_x, double focal_y):
    """
    This function takes a np.ndarray of shape (N, 4) and dtype int32 → x, y, z, reflectivity
    and return a grayscale image of shape (H, W) of values in range [0, 255]

    H, W are the size of the image and focal_x, focal_y the focal lengths (in pixels) of the virtual lidar camera.
    
    Rasterize virtual-camera points (x right, y down, z forward, reflectivity)
    into a grayscale image of shape (H, W).

    If multiple points fall on one pixel, the closest point is kept.
    """
    cdef cnp.uint8_t[:, :] image = np.zeros((H, W), dtype=np.uint8)
    cdef cnp.int32_t max_depth = np.iinfo(np.int32).max
    cdef cnp.int32_t[:, :] depth = np.full((H, W), max_depth, dtype=np.int32)

    cdef double u_0 = W / 2.0 - 0.5
    cdef double v_0 = H / 2.0 - 0.5
    cdef Py_ssize_t i
    cdef int u, v
    cdef double z, u_f, v_f

    for i in range(points.shape[0]):
        z = points[i, 2]
        if z <= 0:
            continue
        u_f = points[i, 0] * focal_x / z + u_0
        v_f = points[i, 1] * focal_y / z + v_0
        # Checked before the cast: <int> truncates towards zero, so -0.5 would become 0
        if u_f < 0 or v_f < 0:
            continue
        u = <int>u_f
        v = <int>v_f

        if u < W and v < H:
            if (
                z < depth[v, u]
                or (
                    z == depth[v, u]
                    and points[i, 3] > image[v, u]
                )
            ):
                depth[v, u] = <int>z
                image[v, u] = points[i, 3]

    return np.asarray(image)