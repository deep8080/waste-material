import 'package:camera/camera.dart';
import 'package:image/image.dart' as img;

/// Converts a [CameraImage] to RGB for TFLite (YUV420 on Android, BGRA on many iOS builds).
img.Image? cameraImageToRgbImage(CameraImage image) {
  if (image.format.group == ImageFormatGroup.yuv420) {
    return yuv420ToRgbImage(image);
  }
  if (image.format.group == ImageFormatGroup.bgra8888) {
    return bgra8888ToRgbImage(image);
  }
  return null;
}

img.Image? bgra8888ToRgbImage(CameraImage image) {
  try {
    final width = image.width;
    final height = image.height;
    final plane = image.planes[0];
    final out = img.Image(width: width, height: height);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        final o = y * plane.bytesPerRow + x * 4;
        final b = plane.bytes[o];
        final g = plane.bytes[o + 1];
        final r = plane.bytes[o + 2];
        out.setPixelRgb(x, y, r, g, b);
      }
    }
    return out;
  } catch (_) {
    return null;
  }
}

/// Converts a [CameraImage] in YUV420 to an [img.Image] in RGB for resizing / TFLite.
img.Image? yuv420ToRgbImage(CameraImage image) {
  try {
    if (image.format.group != ImageFormatGroup.yuv420) {
      return null;
    }
    final width = image.width;
    final height = image.height;
    final uvRowStride = image.planes[1].bytesPerRow;
    final uvPixelStride = image.planes[1].bytesPerPixel ?? 1;

    final out = img.Image(width: width, height: height);

    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];

    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        final yIndex = y * yPlane.bytesPerRow + x;
        final uvIndex =
            uvPixelStride * (x >> 1) + uvRowStride * (y >> 1);

        final yp = yPlane.bytes[yIndex];
        final up = uPlane.bytes[uvIndex];
        final vp = vPlane.bytes[uvIndex];

        var r = (yp + vp * 1436 / 1024 - 179).round().clamp(0, 255);
        var g = (yp - up * 46549 / 131072 + 44 - vp * 93604 / 131072 + 91)
            .round()
            .clamp(0, 255);
        var b = (yp + up * 1814 / 1024 - 227).round().clamp(0, 255);

        out.setPixelRgb(x, y, r, g, b);
      }
    }
    return out;
  } catch (_) {
    return null;
  }
}
