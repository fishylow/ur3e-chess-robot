"""Regenerate realsense_rays_2.59.1.json: reference rays computed by the RealSense SDK itself.

Run with pyrealsense2 2.59.1 installed (e.g. in the camera container) and redirect stdout to the JSON file.
The fixture checks metric_geometry.rays against rs2_deproject_pixel_to_point; never hand-compute it.
"""
import json

import pyrealsense2 as rs

PIXELS = [[0, 0], [1279, 719], [640, 360], [120, 610], [1000, 150]]


def main():
    samples = []
    for model in (rs.distortion.none, rs.distortion.inverse_brown_conrady, rs.distortion.brown_conrady):
        intr = rs.intrinsics()
        intr.width, intr.height = 1280, 720
        intr.fx, intr.fy, intr.ppx, intr.ppy = 675.2, 674.8, 639.4, 359.7
        intr.model, intr.coeffs = model, [0.08, -0.03, .002, -.001, .005]
        samples.append({'camera': {'serial': 'SDK-synthetic', 'width': 1280, 'height': 720,
                                   'intrinsics': {'fx': intr.fx, 'fy': intr.fy, 'ppx': intr.ppx, 'ppy': intr.ppy,
                                                  'model': str(intr.model), 'coeffs': list(intr.coeffs)}},
                        'pixels': PIXELS,
                        'rays': [rs.rs2_deproject_pixel_to_point(intr, pixel, 1.) for pixel in PIXELS]})
    print(json.dumps({'sdk': '2.59.1', 'source': 'rs2_deproject_pixel_to_point', 'samples': samples}, indent=2))


if __name__ == '__main__':
    main()
