import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

void main() {
  runApp(const PlantDiseaseApp());
}

class PlantDiseaseApp extends StatelessWidget {
  const PlantDiseaseApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Merse',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.green),
        useMaterial3: true,
      ),
      home: const HomePage(),
    );
  }
}

class AnalysisItem {
  final String disease;
  final double confidence;
  final DateTime date;

  AnalysisItem({
    required this.disease,
    required this.confidence,
    required this.date,
  });
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  Interpreter? denseNetInterpreter;
  Interpreter? resNetInterpreter;
  Interpreter? efficientNetInterpreter;

  List<String> classNames = [];
  List<AnalysisItem> history = [];

  File? selectedImage;
  String resultText = 'Henüz analiz yapılmadı.';
  String confidenceText = '';
  double confidenceValue = 0.0;

  int currentIndex = 0;
  bool isLoading = false;
  bool modelsLoaded = false;

  String activeModel = 'ResNet';

  @override
  void initState() {
    super.initState();
    loadModelsAndLabels();
  }

  Future<void> loadModelsAndLabels() async {
    try {
      denseNetInterpreter =
          await Interpreter.fromAsset('assets/models/densenet.tflite');
      resNetInterpreter =
          await Interpreter.fromAsset('assets/models/resnet.tflite');
      efficientNetInterpreter =
          await Interpreter.fromAsset('assets/models/efficientnet.tflite');

      final labelsJson = await rootBundle.loadString('assets/class_names.json');
      classNames = List<String>.from(jsonDecode(labelsJson));

      setState(() {
        modelsLoaded = true;
      });
    } catch (e) {
      setState(() {
        resultText = 'Model yükleme hatası: $e';
      });
    }
  }

  Future<void> pickImage(ImageSource source) async {
    final picker = ImagePicker();
    final pickedFile = await picker.pickImage(source: source);

    if (pickedFile == null) return;

    setState(() {
      selectedImage = File(pickedFile.path);
      resultText = 'Analiz yapılıyor...';
      confidenceText = '';
      confidenceValue = 0.0;
    });

    await runPrediction(File(pickedFile.path));
  }

  Future<void> runPrediction(File imageFile) async {
    if (!modelsLoaded ||
        denseNetInterpreter == null ||
        resNetInterpreter == null ||
        efficientNetInterpreter == null ||
        classNames.isEmpty) {
      setState(() {
        resultText = 'Modeller henüz yüklenmedi.';
      });
      return;
    }

    setState(() {
      isLoading = true;
    });

    try {
      final bytes = await imageFile.readAsBytes();
      final originalImage = img.decodeImage(bytes);

      if (originalImage == null) {
        setState(() {
          resultText = 'Görüntü okunamadı.';
          isLoading = false;
        });
        return;
      }

      final resizedImage = img.copyResize(
        originalImage,
        width: 224,
        height: 224,
      );

      final denseInput = prepareDenseNetInput(resizedImage);
      final resInput = prepareResNetInput(resizedImage);
      final effInput = prepareEfficientNetInput(resizedImage);

      final denseOutput = List.generate(
        1,
        (_) => List<double>.filled(classNames.length, 0.0),
      );

      final resOutput = List.generate(
        1,
        (_) => List<double>.filled(classNames.length, 0.0),
      );

      final effOutput = List.generate(
        1,
        (_) => List<double>.filled(classNames.length, 0.0),
      );

      denseNetInterpreter!.run(denseInput, denseOutput);
      resNetInterpreter!.run(resInput, resOutput);
      efficientNetInterpreter!.run(effInput, effOutput);

      final finalOutput = List<double>.filled(classNames.length, 0.0);

      for (int i = 0; i < classNames.length; i++) {
        if (activeModel == 'ResNet') {
          finalOutput[i] = resOutput[0][i];
        } else if (activeModel == 'DenseNet + ResNet') {
          finalOutput[i] =
              denseOutput[0][i] * 0.10 + resOutput[0][i] * 0.90;
        } else {
          finalOutput[i] = denseOutput[0][i] * 0.05 +
              resOutput[0][i] * 0.90 +
              effOutput[0][i] * 0.05;
        }
      }

      int maxIndex = 0;
      double maxScore = finalOutput[0];

      for (int i = 1; i < finalOutput.length; i++) {
        if (finalOutput[i] > maxScore) {
          maxScore = finalOutput[i];
          maxIndex = i;
        }
      }

      final diseaseName = formatClassName(classNames[maxIndex]);

      setState(() {
        confidenceValue = maxScore.clamp(0.0, 1.0);
        confidenceText =
            'Güven Skoru: ${(maxScore * 100).toStringAsFixed(2)}%';

        
        if (maxScore < 0.50) {
  resultText =
      'Güven skoru düşük.\nLütfen daha net bir yaprak fotoğrafı yükleyin.';
} else {
  resultText = diseaseName;
}

history.insert(
  0,
  AnalysisItem(
    disease: diseaseName,
    confidence: maxScore,
    date: DateTime.now(),
  ),
);

        isLoading = false;
      });
    } catch (e) {
      setState(() {
        resultText = 'Tahmin hatası: $e';
        confidenceText = '';
        confidenceValue = 0.0;
        isLoading = false;
      });
    }
  }

  void clearImage() {
    setState(() {
      selectedImage = null;
      resultText = 'Henüz analiz yapılmadı.';
      confidenceText = '';
      confidenceValue = 0.0;
    });
  }

  List<List<List<List<double>>>> prepareDenseNetInput(img.Image image) {
    return [
      List.generate(224, (y) {
        return List.generate(224, (x) {
          final pixel = image.getPixel(x, y);
          final r = pixel.r.toDouble();
          final g = pixel.g.toDouble();
          final b = pixel.b.toDouble();

          return [
            (r / 127.5) - 1.0,
            (g / 127.5) - 1.0,
            (b / 127.5) - 1.0,
          ];
        });
      })
    ];
  }

  List<List<List<List<double>>>> prepareResNetInput(img.Image image) {
    return [
      List.generate(224, (y) {
        return List.generate(224, (x) {
          final pixel = image.getPixel(x, y);
          final r = pixel.r.toDouble();
          final g = pixel.g.toDouble();
          final b = pixel.b.toDouble();

          return [
            b - 103.939,
            g - 116.779,
            r - 123.68,
          ];
        });
      })
    ];
  }

  List<List<List<List<double>>>> prepareEfficientNetInput(img.Image image) {
    return [
      List.generate(224, (y) {
        return List.generate(224, (x) {
          final pixel = image.getPixel(x, y);
          return [
            pixel.r.toDouble(),
            pixel.g.toDouble(),
            pixel.b.toDouble(),
          ];
        });
      })
    ];
  }

  String formatClassName(String rawName) {
    return rawName.replaceAll('___', ' - ').replaceAll('_', ' ');
  }

  @override
  void dispose() {
    denseNetInterpreter?.close();
    resNetInterpreter?.close();
    efficientNetInterpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final pages = [
      buildHomePage(),
      buildHistoryPage(),
      buildStatsPage(),
      buildAboutPage(),
    ];

    return Scaffold(
      backgroundColor: const Color(0xffeef7ef),
      appBar: PreferredSize(
        preferredSize: const Size.fromHeight(90),
        child: buildTopBar(),
      ),
      body: pages[currentIndex],
      bottomNavigationBar: NavigationBar(
        selectedIndex: currentIndex,
        onDestinationSelected: (index) {
          setState(() {
            currentIndex = index;
          });
        },
        destinations: const [
          NavigationDestination(icon: Icon(Icons.home), label: 'Ana Sayfa'),
          NavigationDestination(icon: Icon(Icons.history), label: 'İşlemler'),
          NavigationDestination(icon: Icon(Icons.bar_chart), label: 'İstatistik'),
          NavigationDestination(icon: Icon(Icons.info), label: 'Hakkında'),
        ],
      ),
    );
  }

  Widget buildTopBar() {
    return Container(
      width: double.infinity,
      height: 90,
      color: const Color(0xff166534),
      padding: const EdgeInsets.only(left: 20, top: 18),
      child: const Row(
        children: [
          Icon(
            Icons.eco,
            color: Colors.white,
            size: 32,
          ),
          SizedBox(width: 12),
          Text(
            'Merse',
            style: TextStyle(
              color: Colors.white,
              fontSize: 28,
              fontWeight: FontWeight.bold,
            ),
          ),
        ],
      ),
    );
  }

  Widget buildHomePage() {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(18),
      child: Column(
        children: [
          buildImagePickerCard(),
          const SizedBox(height: 18),
          buildResultCard(),
        ],
      ),
    );
  }

  Widget buildImagePickerCard() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(26),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withOpacity(0.07),
            blurRadius: 14,
            offset: const Offset(0, 5),
          ),
        ],
      ),
      child: Column(
        children: [
          Container(
            width: double.infinity,
            height: 200,
            decoration: BoxDecoration(
              color: const Color(0xfff4fbf5),
              borderRadius: BorderRadius.circular(22),
              border: Border.all(color: Colors.green.shade100),
            ),
            child: selectedImage == null
                ? Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Container(
                        width: 78,
                        height: 78,
                        decoration: BoxDecoration(
                          color: Colors.green.shade50,
                          shape: BoxShape.circle,
                        ),
                        child: Icon(
                          Icons.add_photo_alternate_outlined,
                          size: 42,
                          color: Colors.green.shade600,
                        ),
                      ),
                      const SizedBox(height: 14),
                      const Text(
                        'Fotoğraf seçilmedi',
                        style: TextStyle(
                          fontSize: 17,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 6),
                      const Text(
                        'Yaprak fotoğrafı ekleyerek analizi başlatın',
                        textAlign: TextAlign.center,
                        style: TextStyle(color: Colors.black54),
                      ),
                    ],
                  )
                : ClipRRect(
                    borderRadius: BorderRadius.circular(22),
                    child: Image.file(
                      selectedImage!,
                      fit: BoxFit.cover,
                      width: double.infinity,
                    ),
                  ),
          ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: ElevatedButton.icon(
                  onPressed:
                      isLoading ? null : () => pickImage(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Kamera'),
                  style: buttonStyle(const Color(0xff16a34a)),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: ElevatedButton.icon(
                  onPressed:
                      isLoading ? null : () => pickImage(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Galeri'),
                  style: buttonStyle(const Color(0xff15803d)),
                ),
              ),
            ],
          ),
          if (selectedImage != null) ...[
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: isLoading ? null : clearImage,
              icon: const Icon(Icons.refresh),
              label: const Text('Yeni Görsel Seç'),
              style: OutlinedButton.styleFrom(
                minimumSize: const Size(double.infinity, 46),
                foregroundColor: Colors.green.shade800,
                side: BorderSide(color: Colors.green.shade200),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(16),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }

  ButtonStyle buttonStyle(Color color) {
    return ElevatedButton.styleFrom(
      backgroundColor: color,
      foregroundColor: Colors.white,
      padding: const EdgeInsets.symmetric(vertical: 15),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      elevation: 0,
    );
  }

  Widget buildResultCard() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(24),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withOpacity(0.06),
            blurRadius: 12,
            offset: const Offset(0, 5),
          ),
        ],
      ),
      child: isLoading
          ? const Column(
              children: [
                CircularProgressIndicator(),
                SizedBox(height: 12),
                Text('Görüntü analiz ediliyor...'),
              ],
            )
          : Column(
              children: [
                Icon(Icons.analytics, color: Colors.green.shade700, size: 34),
                const SizedBox(height: 8),
                const Text(
                  'Tahmin Sonucu',
                  style: TextStyle(fontSize: 21, fontWeight: FontWeight.bold),
                ),
                
                const SizedBox(height: 10),

Text(
  resultText,
  textAlign: TextAlign.center,
  style: const TextStyle(
    fontSize: 18,
    fontWeight: FontWeight.bold,
  ),
),
                
                if (confidenceText.isNotEmpty) ...[
                  const SizedBox(height: 14),
                  LinearProgressIndicator(
                    value: confidenceValue,
                    minHeight: 12,
                    borderRadius: BorderRadius.circular(20),
                    backgroundColor: Colors.green.shade100,
                    color:
                        confidenceValue < 0.50 ? Colors.orange : Colors.green,
                  ),
                  const SizedBox(height: 8),
                  Text(
                    confidenceText,
                    style: TextStyle(
                      color: confidenceValue < 0.50
                          ? Colors.orange.shade800
                          : Colors.green.shade800,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ],
              ],
            ),
    );
  }

  Widget buildHistoryPage() {
    return Padding(
      padding: const EdgeInsets.all(18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'İşlem Geçmişi',
            style: TextStyle(fontSize: 26, fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 14),
          Expanded(
            child: history.isEmpty
                ? const Center(child: Text('Henüz analiz yapılmadı.'))
                : ListView.builder(
                    itemCount: history.length,
                    itemBuilder: (context, index) {
                      return buildHistoryTile(history[index]);
                    },
                  ),
          ),
        ],
      ),
    );
  }

  Widget buildHistoryTile(AnalysisItem item) {
    return Card(
      elevation: 0,
      color: Colors.green.shade50,
      margin: const EdgeInsets.only(bottom: 10),
      child: ListTile(
        leading: const CircleAvatar(
          backgroundColor: Colors.green,
          child: Icon(Icons.eco, color: Colors.white),
        ),
        title: Text(
          item.disease,
          style: const TextStyle(fontWeight: FontWeight.bold),
        ),
        subtitle: Text(formatDate(item.date)),
        trailing: Text(
          '${(item.confidence * 100).toStringAsFixed(1)}%',
          style: const TextStyle(
            fontWeight: FontWeight.bold,
            color: Colors.green,
          ),
        ),
      ),
    );
  }

  Widget buildStatsPage() {
    final total = history.length;
    final best = history.isEmpty
        ? '-'
        : history.reduce((a, b) => a.confidence > b.confidence ? a : b).disease;

    return SingleChildScrollView(
      padding: const EdgeInsets.all(18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'İstatistik',
            style: TextStyle(fontSize: 26, fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 18),
          buildStatCard('Toplam Analiz', total.toString(), Icons.analytics),
          buildStatCard('En Yüksek Güvenli Sonuç', best, Icons.star),
          buildModelSelector(),
        ],
      ),
    );
  }

  Widget buildModelSelector() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(22),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Row(
            children: [
              Icon(Icons.memory, color: Colors.green),
              SizedBox(width: 10),
              Text(
                'Aktif Model',
                style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
              ),
            ],
          ),
          const SizedBox(height: 14),
          Wrap(
            spacing: 10,
            runSpacing: 10,
            children: [
              modelChip('ResNet'),
              modelChip('DenseNet + ResNet'),
              modelChip('DenseNet + ResNet + EfficientNet'),
            ],
          ),
        ],
      ),
    );
  }

  Widget modelChip(String modelName) {
    final selected = activeModel == modelName;

    return ChoiceChip(
      label: Text(modelName),
      selected: selected,
      selectedColor: Colors.green.shade200,
      backgroundColor: Colors.green.shade50,
      labelStyle: TextStyle(
        color: selected ? Colors.green.shade900 : Colors.black87,
        fontWeight: selected ? FontWeight.bold : FontWeight.normal,
      ),
      onSelected: (_) {
        setState(() {
          activeModel = modelName;
        });
      },
    );
  }

  Widget buildStatCard(String title, String value, IconData icon) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 14),
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(22),
      ),
      child: Row(
        children: [
          CircleAvatar(
            backgroundColor: Colors.green.shade100,
            child: Icon(icon, color: Colors.green.shade800),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(title, style: const TextStyle(color: Colors.black54)),
                const SizedBox(height: 5),
                Text(
                  value,
                  style: const TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ],
            ),
          )
        ],
      ),
    );
  }

  Widget buildAboutPage() {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Hakkında',
            style: TextStyle(fontSize: 26, fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 16),
          buildInfoCard(
            'Proje Amacı',
            'Bu uygulama, bitki yaprak görüntülerinden hastalık tespiti yapmak için geliştirilmiştir.',
          ),
          buildInfoCard(
            'Model Mimarisi',
            'DenseNet121, ResNet152 ve EfficientNetV2S modelleri birlikte kullanılmıştır.',
          ),
          buildInfoCard(
            'Mobil Çalışma',
            'Model dosyaları TensorFlow Lite formatına dönüştürülmüş ve cihaz üzerinde çalışacak şekilde entegre edilmiştir.',
          ),
          
        ],
      ),
    );
  }

  Widget buildInfoCard(String title, String text) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 14),
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(22),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            title,
            style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 8),
          Text(text, style: const TextStyle(height: 1.4)),
        ],
      ),
    );
  }

  String formatDate(DateTime date) {
    return '${date.day}.${date.month}.${date.year}  ${date.hour}:${date.minute.toString().padLeft(2, '0')}';
  }
}