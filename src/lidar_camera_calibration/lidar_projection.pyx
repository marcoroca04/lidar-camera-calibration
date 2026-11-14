import numpy as np
cimport numpy as cnp
cimport cython

@cython.boundscheck(False)
@cython.wraparound(False)
def lidar_point_to_image(cnp.int32_t[:, :] points, int H, int W, double focal_x, double focal_y):
    """
    This function takes a np.ndarray of shape (N, 4) and dtype int32 → x, y, z, reflectivity
    and returns reflectivity and depth images of shape (H, W).

    If multiple points fall on one pixel, the closest point is kept.
    """
    cdef cnp.uint8_t[:, :] reflectivity = np.zeros((H, W), dtype=np.uint8)
    cdef cnp.int32_t max_depth = np.iinfo(np.int32).max
    cdef cnp.int32_t[:, :] depth = np.full((H, W), max_depth, dtype=np.int32)

    cdef double u_0 = H / 2.0
    cdef double v_0 = W / 2.0
    cdef Py_ssize_t i
    cdef int u, v
    cdef double z, u_f, v_f

    for i in range(points.shape[0]):
        z = points[i, 2]
        if z <= 0:
            continue

        u_f = points[i, 0] * focal_x / z + u_0
        v_f = points[i, 1] * focal_y / z + v_0

        if u_f < 0 or v_f < 0:
            continue

        u = <int>u_f
        v = <int>v_f

        if u < H and v < W:
            if (
                z < depth[H - 1 - u, W - 1 - v]
                or (
                    z == depth[H - 1 - u, W - 1 - v]
                    and points[i, 3] > reflectivity[H - 1 - u, W - 1 - v]
                )
            ):
                depth[H - 1 - u, W - 1 - v] = <int>z
                reflectivity[H - 1 - u, W - 1 - v] = points[i, 3]

    depth_image = np.asarray(depth)
    depth_image[depth_image == max_depth] = 0

    return np.asarray(reflectivity), depth_image
