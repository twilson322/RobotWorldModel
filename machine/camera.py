"""The camera module of the small computer."""

SIZE = (1152, 864)
EXPOSURE = 4000  # us. A puck at 1 m/s moves 4 mm in that time, so the room has to be bright.


class Camera:
    def __init__(self):
        from picamera2 import Picamera2

        self.device = Picamera2()
        self.device.configure(self.device.create_video_configuration({"size": SIZE, "format": "BGR888"}, buffer_count=2))
        self.device.set_controls({"FrameRate": 50, "ExposureTime": EXPOSURE, "AwbEnable": True})
        self.device.start()

    def photo(self):
        """Rows, columns, red, green and blue of the next picture."""
        return self.device.capture_array("main")
