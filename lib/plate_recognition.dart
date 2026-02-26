import 'package:tflite_flutter/tflite_flutter.dart';
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'package:flutter/services.dart';

import 'dart:math';

double max(double a, double b) => a > b ? a : b;
double min(double a, double b) => a < b ? a : b;

class PlateRecognizer {
  late Interpreter detector;
  late Interpreter ocr;

  Future<void> loadModels() async {
    try {
      detector = await Interpreter.fromAsset('assets/LP_detector_nano_61.tflite');
      ocr = await Interpreter.fromAsset('assets/LP_ocr_nano_62.tflite');

      print('Detector input: ${detector.getInputTensor(0).shape}');
      print('Detector output: ${detector.getOutputTensor(0).shape}');
      print('OCR input: ${ocr.getInputTensor(0).shape}');
      print('OCR output: ${ocr.getOutputTensor(0).shape}');
    } catch (e) {
      throw Exception('Lỗi tải model: ${e.toString()}');
    }
  }

  Future<List<double>> detectPlate(img.Image image) async {
    final int originalWidth = image.width;
    final int originalHeight = image.height;

    // Tính tỉ lệ resize và padding
    final double scale = min(640.0 / originalWidth, 640.0 / originalHeight);
    final int newWidth = (originalWidth * scale).round();
    final int newHeight = (originalHeight * scale).round();
    final int padW = (640 - newWidth) ~/ 2;
    final int padH = (640 - newHeight) ~/ 2;

    // Tạo ảnh mới với padding
    final img.Image resized = img.Image(width: 640, height: 640);
    final img.Image temp = img.copyResize(image, width: newWidth, height: newHeight);

    // Đặt ảnh vào giữa với padding
    for (int y = 0; y < newHeight; y++) {
      for (int x = 0; x < newWidth; x++) {
        resized.setPixel(padW + x, padH + y, temp.getPixel(x, y));
      }
    }

    // Tối ưu hóa: Sử dụng Float32List để giảm bộ nhớ
    final input = Float32List(1 * 640 * 640 * 3);
    int index = 0;

    for (int y = 0; y < 640; y++) {
      for (int x = 0; x < 640; x++) {
        final pixel = resized.getPixel(x, y);
        input[index++] = pixel.r / 255.0;
        input[index++] = pixel.g / 255.0;
        input[index++] = pixel.b / 255.0;
      }
    }

    final output = Float32List(1 * 25200 * 6);
    detector.run(input.buffer, output.buffer);

    // Tìm bbox có confidence cao nhất
    double bestConf = 0;
    List<double> bestBox = [];

    for (int i = 0; i < 25200; i++) {
      final offset = i * 6;
      final conf = output[offset + 4];

      if (conf > bestConf) {
        bestConf = conf;
        bestBox = [
          output[offset],
          output[offset + 1],
          output[offset + 2],
          output[offset + 3],
          conf
        ];
      }
    }

    if (bestConf > 0.5) {
      double cx = bestBox[0] * 640;
      double cy = bestBox[1] * 640;
      double w = bestBox[2] * 640;
      double h = bestBox[3] * 640;

      // Tính tọa độ thực (loại bỏ padding)
      double x1 = (cx - w / 2 - padW) / scale;
      double y1 = (cy - h / 2 - padH) / scale;
      double x2 = (cx + w / 2 - padW) / scale;
      double y2 = (cy + h / 2 - padH) / scale;

      // Đảm bảo tọa độ nằm trong ảnh gốc
      x1 = x1.clamp(0, originalWidth - 1).toDouble();
      y1 = y1.clamp(0, originalHeight - 1).toDouble();
      x2 = x2.clamp(0, originalWidth - 1).toDouble();
      y2 = y2.clamp(0, originalHeight - 1).toDouble();

      return [x1, y1, x2 - x1, y2 - y1];
    }

    return []; // Không phát hiện
  }

  img.Image drawBoundingBox(img.Image image, List<double> bbox) {
    final x = bbox[0].toInt();
    final y = bbox[1].toInt();
    final w = bbox[2].toInt();
    final h = bbox[3].toInt();

    // Vẽ khung màu đỏ
    img.drawRect(
      image,
      x1: x,
      y1: y,
      x2: x + w,
      y2: y + h,
      color: img.ColorRgb8(255, 0, 0),
      thickness: 3,
    );

    return image;
  }

  img.Image deskew(img.Image image, int angle1, int angle2) {
    // Xoay ảnh với góc xoay tổng hợp
    final angle = angle1 * 10 + angle2 * 5;
    return img.copyRotate(image, angle: angle.toDouble());
  }

  Future<String> recognizeCharacters(img.Image croppedPlate) async {
    // Thử nhiều góc deskew khác nhau
    for (int cc = 0; cc < 2; cc++) {
      for (int ct = 0; ct < 2; ct++) {
        img.Image deskewed = deskew(croppedPlate, cc, ct);
        String result = await _recognizeSingleImage(deskewed);

        if (result.isNotEmpty && result != "unknown") {
          return postProcessPlateText(result);
        }
      }
    }

    return "unknown";
  }

  Future<String> _recognizeSingleImage(img.Image image) async {
    final int originalWidth = image.width;
    final int originalHeight = image.height;

    // Tính tỉ lệ resize và padding
    final double scale = min(320.0 / originalWidth, 320.0 / originalHeight);
    final int newWidth = (originalWidth * scale).round();
    final int newHeight = (originalHeight * scale).round();
    final int padW = (320 - newWidth) ~/ 2;
    final int padH = (320 - newHeight) ~/ 2;

    // Tạo ảnh mới với padding
    final img.Image resized = img.Image(width: 320, height: 320);
    final img.Image temp = img.copyResize(image, width: newWidth, height: newHeight);

    // Đặt ảnh vào giữa với padding
    for (int y = 0; y < newHeight; y++) {
      for (int x = 0; x < newWidth; x++) {
        resized.setPixel(padW + x, padH + y, temp.getPixel(x, y));
      }
    }

    // Tối ưu hóa: Sử dụng Float32List để giảm bộ nhớ
    final input = Float32List(1 * 320 * 320 * 3);
    int index = 0;

    for (int y = 0; y < 320; y++) {
      for (int x = 0; x < 320; x++) {
        final pixel = resized.getPixel(x, y);
        input[index++] = pixel.r / 255.0;
        input[index++] = pixel.g / 255.0;
        input[index++] = pixel.b / 255.0;
      }
    }

    final outputShape = ocr.getOutputTensor(0).shape;
    final output = Float32List(outputShape.reduce((a, b) => a * b));
    ocr.run(input.buffer, output.buffer);

    // Xử lý kết quả theo cách của YOLOv5
    return _processYoloOutput(output);
  }

  String _processYoloOutput(Float32List output) {
    final List<Detection> detections = [];
    final double confidenceThreshold = 0.3;
    final double nmsThreshold = 0.4;

    // Thu thập các detection đạt ngưỡng confidence
    for (int i = 0; i < 6300; i++) {
      final offset = i * 35;
      final conf = output[offset + 4];

      if (conf < confidenceThreshold) continue;

      double maxProb = 0;
      int bestClass = -1;
      for (int j = 5; j < 35; j++) {
        final prob = output[offset + j];
        if (prob > maxProb) {
          maxProb = prob;
          bestClass = j - 5;
        }
      }

      if (bestClass < 0 || bestClass >= _charset.length) continue;

      final cx = output[offset] * 320;
      final cy = output[offset + 1] * 320;
      final w = output[offset + 2] * 320;
      final h = output[offset + 3] * 320;
      final x1 = cx - w / 2;
      final y1 = cy - h / 2;
      final x2 = cx + w / 2;
      final y2 = cy + h / 2;

      detections.add(Detection(
        x1: x1,
        y1: y1,
        x2: x2,
        y2: y2,
        confidence: conf,
        classId: bestClass,
        className: _charset[bestClass],
      ));
    }

    // Áp dụng Non-Max Suppression (NMS)
    detections.sort((a, b) => b.confidence.compareTo(a.confidence));
    final List<Detection> finalDetections = [];
    for (var i = 0; i < detections.length; i++) {
      bool include = true;
      for (var j = 0; j < finalDetections.length; j++) {
        final iou = _calculateIOU(detections[i], finalDetections[j]);
        if (iou > nmsThreshold) {
          include = false;
          break;
        }
      }
      if (include) {
        finalDetections.add(detections[i]);
      }
    }

    // Kiểm tra số lượng ký tự hợp lệ
    if (finalDetections.isEmpty || finalDetections.length < 7 || finalDetections.length > 10) {
      return "unknown";
    }

    // Tính toán tọa độ trung tâm và yMean
    final List<Map<String, dynamic>> centerList = [];
    double ySum = 0.0;
    double totalHeight = 0.0;

    for (var det in finalDetections) {
      final xCenter = (det.x1 + det.x2) / 2;
      final yCenter = (det.y1 + det.y2) / 2;
      ySum += yCenter;
      totalHeight += (det.y2 - det.y1);
      centerList.add({
        'x': xCenter,
        'y': yCenter,
        'className': det.className,
      });
    }
    final yMean = ySum / centerList.length;
    final avgHeight = totalHeight / finalDetections.length;

    // Kiểm tra loại biển số (1 hay 2 dòng)
    bool isOneLine = _checkLicensePlateType(centerList, avgHeight);

    // Xử lý cho biển số 2 dòng: Nối liền không dấu -
    if (!isOneLine) {
      final List<Map<String, dynamic>> line1 = [];
      final List<Map<String, dynamic>> line2 = [];
      for (var point in centerList) {
        if (point['y'] < yMean) {
          line1.add(point);
        } else {
          line2.add(point);
        }
      }

      line1.sort((a, b) => a['x'].compareTo(b['x']));
      line2.sort((a, b) => a['x'].compareTo(b['x']));

      final result1 = line1.map((p) => p['className']).join();
      final result2 = line2.map((p) => p['className']).join();

      return result1 + result2; // Nối liền hai dòng
    }
    // Xử lý cho biển số 1 dòng
    else {
      centerList.sort((a, b) => a['x'].compareTo(b['x']));
      return centerList.map((p) => p['className']).join();
    }
  }

  // Hàm kiểm tra loại biển số
  bool _checkLicensePlateType(List<Map<String, dynamic>> centerList, double avgHeight) {
    double sumY = 0.0;
    for (var point in centerList) {
      sumY += point['y'];
    }
    final yMean = sumY / centerList.length;

    double variance = 0.0;
    for (var point in centerList) {
      variance += pow(point['y'] - yMean, 2);
    }
    final stdDev = sqrt(variance / centerList.length);

    if (stdDev > avgHeight * 0.3) {
      return false;
    }

    final yValues = centerList.map((p) => p['y']).toList()..sort();
    final gapThreshold = avgHeight * 1.2;

    for (int i = 1; i < yValues.length; i++) {
      if (yValues[i] - yValues[i - 1] > gapThreshold) {
        return false;
      }
    }

    return true;
  }

  // Hàm tính IoU
  double _calculateIOU(Detection a, Detection b) {
    final interX1 = max(a.x1, b.x1);
    final interY1 = max(a.y1, b.y1);
    final interX2 = min(a.x2, b.x2);
    final interY2 = min(a.y2, b.y2);

    final interArea = max(0, interX2 - interX1) * max(0, interY2 - interY1);
    final areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
    final areaB = (b.x2 - b.x1) * (b.y2 - b.y1);

    return interArea / (areaA + areaB - interArea);
  }

  String postProcessPlateText(String text) {
    return _correctLine(text);
  }

  String _correctLine(String line) {
    final Map<String, String> charToNumber = {
      'Z': '2', 'D': '0', 'S': '5', 'B': '8',
      'G': '6', 'T': '1', 'U': '0',
      'I': '1', 'R': '2', 'A': '4', 'E': '3',
    };

    final Map<String, String> numberToChar = {
      '2': 'Z', '0': 'D', '5': 'S', '8': 'B',
      '6': 'G', '1': 'T', '4': 'A', '3': 'E',
    };

    final chars = line.split('');
    for (int i = 0; i < chars.length; i++) {
      if (i < 2) {
        if (charToNumber.containsKey(chars[i])) {
          chars[i] = charToNumber[chars[i]]!;
        }
      } else if (i == 2) {
        if (numberToChar.containsKey(chars[i])) {
          chars[i] = numberToChar[chars[i]]!;
        }
      } else if (i >= 4) {
        if (charToNumber.containsKey(chars[i])) {
          chars[i] = charToNumber[chars[i]]!;
        }
      }
    }
    return chars.join();
  }

  final List<String> _charset = [
    '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
    'K', 'L', 'M', 'N', 'P', 'S', 'T', 'U',
    'V', 'X', 'Y', 'Z', '0'
  ];
}

class Detection {
  final double x1, y1, x2, y2;
  final double confidence;
  final int classId;
  final String className;

  Detection({
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
    required this.confidence,
    required this.classId,
    required this.className,
  });
}
