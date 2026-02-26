import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'plate_recognition.dart';
import 'package:image/image.dart' as img;
import 'dart:typed_data';
import 'dart:math';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  runApp(MyApp(camera: cameras.first));
}

class MyApp extends StatelessWidget {
  final CameraDescription camera;

  const MyApp({required this.camera, Key? key}) : super(key: key);

  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Biển số xe',
      theme: ThemeData(
        primarySwatch: Colors.blue,
        scaffoldBackgroundColor: Colors.grey[100],
        cardTheme: CardThemeData( // Đã sửa thành CardTheme
          elevation: 4,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.all(Radius.circular(16)),
          ),
        ),
      ),
      home: PlateRecognitionPage(camera: camera),
      debugShowCheckedModeBanner: false,
    );
  }
}

class PlateRecognitionPage extends StatefulWidget {
  final CameraDescription camera;

  const PlateRecognitionPage({required this.camera, Key? key}) : super(key: key);

  @override
  State<PlateRecognitionPage> createState() => _PlateRecognitionPageState();
}

class _PlateRecognitionPageState extends State<PlateRecognitionPage> {
  late CameraController _controller;
  final PlateRecognizer recognizer = PlateRecognizer();
  String result = "Sẵn sàng nhận dạng";
  bool _isProcessing = false;
  Uint8List? _annotatedImageBytes;
  double _aspectRatio = 1.0;
  bool _showResult = false;

  // Thêm biến quản lý trạng thái flash
  FlashMode _flashMode = FlashMode.off;
  bool _isFlashSupported = false;

  @override
  void initState() {
    super.initState();
    _initializeCamera();
  }

  Future<void> _initializeCamera() async {
    _controller = CameraController(widget.camera, ResolutionPreset.medium);
    await _controller.initialize();

    // Kiểm tra flash bằng thử cài chế độ
    bool flashSupported;
    try {
      await _controller.setFlashMode(FlashMode.off);
      flashSupported = true;
    } catch (e) {
      flashSupported = false;
    }

    final previewSize = _controller.value.previewSize;
    if (previewSize != null) {
      setState(() {
        _aspectRatio = previewSize.height / previewSize.width;
        _isFlashSupported = flashSupported;
        print("Flash Supported: $_isFlashSupported");
      });
    }

    await recognizer.loadModels();
    if (mounted) setState(() {});
  }

  // Hàm chuyển đổi chế độ flash
  Future<void> _toggleFlash() async {
    if (!_isFlashSupported) return;

    FlashMode newMode;
    switch (_flashMode) {
      case FlashMode.off:
        newMode = FlashMode.auto;
        break;
      case FlashMode.auto:
        newMode = FlashMode.always;
        break;
      case FlashMode.always:
      default:
        newMode = FlashMode.off;
    }

    await _controller.setFlashMode(newMode);
    setState(() {
      _flashMode = newMode;
    });
  }

  // Hàm lấy icon flash tương ứng
  IconData _getFlashIcon() {
    switch (_flashMode) {
      case FlashMode.off:
        return Icons.flash_off;
      case FlashMode.auto:
        return Icons.flash_auto;
      case FlashMode.always:
        return Icons.flash_on;
      default:
        return Icons.flash_off;
    }
  }

  Future<void> captureAndRecognize() async {
    if (_isProcessing || !_controller.value.isInitialized) return;

    setState(() {
      _isProcessing = true;
      result = "Đang xử lý...";
      _showResult = false;
    });

    try {
      final XFile file = await _controller.takePicture();
      final bytes = await file.readAsBytes();
      final img.Image? image = img.decodeImage(bytes);

      if (image == null) {
        setState(() => result = "Lỗi khi đọc ảnh");
        return;
      }

      final bbox = await recognizer.detectPlate(image);

      if (bbox.isEmpty) {
        setState(() => result = "Không phát hiện biển số");
        return;
      }

      final annotatedImage = img.Image.from(image);
      recognizer.drawBoundingBox(annotatedImage, bbox);
      final pngBytes = img.encodePng(annotatedImage);

      setState(() {
        _annotatedImageBytes = Uint8List.fromList(pngBytes);
      });

      final cropped = _cropImage(image, bbox);
      final lpText = await recognizer.recognizeCharacters(cropped);

      setState(() {
        result = lpText.isNotEmpty ? "Biển số: $lpText" : "Không nhận dạng được";
        _showResult = true;
      });
    } catch (e) {
      setState(() => result = "Lỗi: ${e.toString()}");
    } finally {
      setState(() => _isProcessing = false);
    }
  }

  img.Image _cropImage(img.Image image, List<double> bbox) {
    int x = bbox[0].toInt().clamp(0, image.width - 1);
    int y = bbox[1].toInt().clamp(0, image.height - 1);
    int w = bbox[2].toInt().clamp(1, image.width - x);
    int h = bbox[3].toInt().clamp(1, image.height - y);

    return img.copyCrop(image, x: x, y: y, width: w, height: h);
  }

  void _showResultDialog() {
    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: const Row(
          children: [
            Icon(Icons.car_rental, color: Colors.green),
            SizedBox(width: 10),
            Text('Kết quả nhận dạng'),
          ],
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              result,
              style: TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.bold,
                color: result.startsWith("Biển số")
                    ? Colors.green
                    : Colors.red,
              ),
            ),
            const SizedBox(height: 20),
            if (_annotatedImageBytes != null)
              GestureDetector(
                onTap: _showFullImage,
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(12),
                  child: Image.memory(_annotatedImageBytes!),
                ),
              ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Đóng'),
          ),
        ],
      ),
    );
  }

  void _showFullImage() {
    if (_annotatedImageBytes == null) return;

    showDialog(
      context: context,
      builder: (context) => Dialog(
        insetPadding: const EdgeInsets.all(20),
        child: InteractiveViewer(
          panEnabled: true,
          minScale: 0.5,
          maxScale: 4,
          child: Image.memory(_annotatedImageBytes!),
        ),
      ),  
    );
  }

  @override
  Widget build(BuildContext context) {
    final screenHeight = MediaQuery.of(context).size.height;
    final cameraHeight = min(screenHeight * 0.55, 500);

    if (!_controller.value.isInitialized) {
      return Scaffold(
        body: Center(
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              const CircularProgressIndicator(),
              const SizedBox(height: 20),
              Text(
                'Đang khởi tạo camera...',
                style: Theme.of(context).textTheme.titleMedium,
              ),
            ],
          ),
        ),
      );
    }

    return Scaffold(
      appBar: AppBar(
        title: const Text('Biển số xe'),
        centerTitle: true,
        actions: [
          // Nút điều khiển flash
          if (_isFlashSupported)
            IconButton(
              icon: Icon(
                _getFlashIcon(),
                // color: _flashMode != FlashMode.off ? Colors.amber : Colors.white,
                color: _flashMode != FlashMode.off ? Colors.amber : Color(0xFF48454E),
                // color: const Color(0xFF48454E),
              ),
              onPressed: _toggleFlash,
              tooltip: 'Chế độ đèn flash',
            ),
          IconButton(
            icon: const Icon(Icons.camera_alt),
            onPressed: () {
              // Xử lý chọn camera
            },
          ),
          IconButton(
            icon: const Icon(Icons.settings),
            onPressed: () {
              // Xử lý cài đặt
            },
          ),
        ],
      ),
      body: Stack(
        children: [
          // Nội dung chính với khả năng cuộn
          SingleChildScrollView(
            child: Column(
              children: [
                // Camera preview
                Container(
                  height: cameraHeight,
                  margin: const EdgeInsets.all(16),
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(16),
                    child: AspectRatio(
                      aspectRatio: _aspectRatio,
                      child: CameraPreview(_controller),
                    ),
                  ),
                ),

                // Nút xem kết quả (chỉ hiển thị khi có kết quả)
                if (_showResult)
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 20),
                    child: ElevatedButton.icon(
                      onPressed: _showResultDialog,
                      icon: const Icon(Icons.visibility),
                      label: const Text('Xem kết quả chi tiết'),
                      style: ElevatedButton.styleFrom(
                        padding: const EdgeInsets.symmetric(vertical: 12),
                      ),
                    ),
                  ),

                // Kết quả tóm tắt
                if (_showResult)
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 10),
                    child: Card(
                      child: Padding(
                        padding: const EdgeInsets.all(16),
                        child: Row(
                          children: [
                            Icon(
                              Icons.car_repair,
                              color: result.startsWith("Biển số")
                                  ? Colors.green
                                  : Colors.red,
                              size: 36,
                            ),
                            const SizedBox(width: 16),
                            Expanded(
                              child: Text(
                                result,
                                style: TextStyle(
                                  fontSize: 18,
                                  fontWeight: FontWeight.bold,
                                  color: result.startsWith("Biển số")
                                      ? Colors.green
                                      : Colors.red,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),

                // Ảnh kết quả (thu nhỏ)
                if (_annotatedImageBytes != null)
                  Padding(
                    padding: const EdgeInsets.all(16),
                    child: GestureDetector(
                      onTap: _showFullImage,
                      child: Hero(
                        tag: 'resultImage',
                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(16),
                          child: Image.memory(
                            _annotatedImageBytes!,
                            fit: BoxFit.cover,
                            height: 120,
                          ),
                        ),
                      ),
                    ),
                  ),

                const SizedBox(height: 80), // Khoảng trống cho FAB
              ],
            ),
          ),

          // Overlay loading
          if (_isProcessing)
            ModalBarrier(
              color: Colors.black.withOpacity(0.4),
              dismissible: false,
            ),

          if (_isProcessing)
            const Center(
              child: CircularProgressIndicator(
                valueColor: AlwaysStoppedAnimation(Colors.white),
                strokeWidth: 4,
              ),
            ),
        ],
      ),
      floatingActionButton: FloatingActionButton(
        onPressed: captureAndRecognize,
        backgroundColor: Colors.blue,
        foregroundColor: Colors.white,
        elevation: 4,
        child: const Icon(Icons.camera_alt, size: 32),
      ),
      floatingActionButtonLocation: FloatingActionButtonLocation.centerFloat,
    );
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }
}