"""Read SDK device/profile information without starting streams or changing firmware."""
import json
import pyrealsense2 as rs


def main():
    context = rs.context()
    devices = []
    for device in context.query_devices():
        info = {key: device.get_info(getattr(rs.camera_info, key))
                for key in ('name', 'serial_number', 'firmware_version', 'usb_type_descriptor')
                if device.supports(getattr(rs.camera_info, key))}
        profiles = set()
        for sensor in device.query_sensors():
            for profile in sensor.get_stream_profiles():
                if profile.stream_type() == rs.stream.color and profile.is_video_stream_profile():
                    video = profile.as_video_stream_profile()
                    profiles.add((video.width(), video.height(), profile.fps(), str(profile.format())))
        info['color_profiles'] = [dict(width=w, height=h, fps=f, format=fmt)
                                  for w, h, f, fmt in sorted(profiles)]
        devices.append(info)
    print(json.dumps({'sdk_version': getattr(rs, '__version__', '2.59.1 (build pin)'),
                      'devices': devices}, indent=2))
    return 0 if devices else 2


if __name__ == '__main__':
    raise SystemExit(main())
