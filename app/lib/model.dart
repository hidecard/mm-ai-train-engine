/// Model representation + inference for Mm AI Train Engine.
///
/// The JSON format is exactly the format exported by the Rust CLI
/// (`mm-ai-train export --out model.json`): weights, architecture, feature
/// names, standardization, and the user-defined output specification
/// (class names / output names). A model trained in this app exports to the
/// same JSON and loads in the Rust CLI, and vice versa.
library;

import 'dart:convert';
import 'dart:math' as math;

class Param {
  Param(this.name, this.shape, this.data);
  final String name;
  final List<int> shape;
  final List<double> data;
}

class MmModel {
  MmModel({
    required this.classification,
    required this.activation,
    required this.sizes,
    required this.featureNames,
    required this.labelName,
    required this.classNames,
    required this.outputNames,
    required this.mean,
    required this.std,
    required this.targetMean,
    required this.targetStd,
    required this.finalLoss,
    required this.finalAccuracy,
    required this.params,
  });

  final bool classification;
  final String activation; // relu | tanh | sigmoid
  final List<int> sizes;
  final List<String> featureNames;
  final String labelName;
  final List<String> classNames;
  final List<String> outputNames;
  final List<double> mean;
  final List<double> std;
  final List<double> targetMean;
  final List<double> targetStd;
  final double finalLoss;
  final double? finalAccuracy;
  final List<Param> params;

  int get paramCount => params.fold(0, (sum, p) => sum + p.data.length);
  int get outputDim => sizes.last;

  String get taskName => classification ? 'classification' : 'regression';

  String get outputSpec => classification
      ? 'classes: ${classNames.join(', ')}'
      : 'output: ${outputNames.join(', ')}';

  /// Parse the exported JSON format. Throws [FormatException] with a clear
  /// message on invalid input — never fabricates a model.
  factory MmModel.fromJsonString(String text) {
    final Object? decoded;
    try {
      decoded = jsonDecode(text);
    } on FormatException catch (e) {
      throw FormatException('Invalid model JSON: ${e.message}');
    }
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('Model JSON must be an object');
    }
    final json = decoded;
    if (json['format'] != 'mm-ai-train-engine-model') {
      throw FormatException(
          'Unknown model format: ${json['format']} (expected mm-ai-train-engine-model)');
    }
    final task = json['task'];
    if (task != 'classification' && task != 'regression') {
      throw FormatException('Unknown task: $task');
    }
    final activation = json['activation'] as String? ?? 'relu';
    if (!['relu', 'tanh', 'sigmoid'].contains(activation)) {
      throw FormatException('Unknown activation: $activation');
    }
    List<double> doubles(Object? value, String field) {
      if (value is! List) {
        throw FormatException('Field "$field" must be an array of numbers');
      }
      return value.map((v) {
        if (v is! num) {
          throw FormatException('Field "$field" must contain only numbers');
        }
        return v.toDouble();
      }).toList();
    }

    List<String> strings(Object? value, String field) {
      if (value is! List) {
        throw FormatException('Field "$field" must be an array of strings');
      }
      return value.map((v) => v.toString()).toList();
    }

    List<int> ints(Object? value, String field) {
      if (value is! List) {
        throw FormatException('Field "$field" must be an array of integers');
      }
      return value.map((v) {
        if (v is! num) {
          throw FormatException('Field "$field" must contain only integers');
        }
        return v.toInt();
      }).toList();
    }

    final standardization =
        json['standardization'] as Map<String, dynamic>? ?? const {};
    final targetStandardization =
        json['target_standardization'] as Map<String, dynamic>? ?? const {};
    final paramsJson = json['params'];
    if (paramsJson is! List || paramsJson.isEmpty) {
      throw const FormatException('Model JSON has no params');
    }
    final params = paramsJson.map((entry) {
      final map = entry as Map<String, dynamic>;
      final shape = ints(map['shape'], 'shape');
      final data = doubles(map['data'], 'data');
      final expected = shape.fold(1, (a, b) => a * b);
      if (data.length != expected) {
        throw FormatException(
            'Param ${map['name']}: data length ${data.length} != shape $shape');
      }
      return Param(map['name'].toString(), shape, data);
    }).toList();

    final model = MmModel(
      classification: task == 'classification',
      activation: activation,
      sizes: ints(json['sizes'], 'sizes'),
      featureNames: strings(json['feature_names'], 'feature_names'),
      labelName: json['label_name']?.toString() ?? 'label',
      classNames: strings(json['class_names'], 'class_names'),
      outputNames: strings(json['output_names'], 'output_names'),
      mean: doubles(standardization['mean'], 'mean'),
      std: doubles(standardization['std'], 'std'),
      targetMean: doubles(targetStandardization['mean'], 'target mean'),
      targetStd: doubles(targetStandardization['std'], 'target std'),
      finalLoss: (json['final_loss'] as num?)?.toDouble() ?? 0,
      finalAccuracy: (json['final_accuracy'] as num?)?.toDouble(),
      params: params,
    );
    if (model.sizes.length < 2) {
      throw const FormatException('Model sizes must have at least input+output');
    }
    if (model.mean.length != model.featureNames.length ||
        model.std.length != model.featureNames.length) {
      throw const FormatException(
          'Standardization stats do not match feature names');
    }
    if (model.params.length != (model.sizes.length - 1) * 2) {
      throw FormatException(
          'Expected ${(model.sizes.length - 1) * 2} params for sizes ${model.sizes}, got ${model.params.length}');
    }
    return model;
  }

  /// Serialize to the exact JSON format the Rust CLI exports/loads.
  String toJsonString() {
    final map = <String, dynamic>{
      'format': 'mm-ai-train-engine-model',
      'version': 1,
      'task': taskName,
      'activation': activation,
      'sizes': sizes,
      'feature_names': featureNames,
      'label_name': labelName,
      'class_names': classNames,
      'output_names': outputNames,
      'standardization': {'mean': mean, 'std': std},
      'target_standardization': {'mean': targetMean, 'std': targetStd},
      'final_loss': finalLoss,
      'final_accuracy': finalAccuracy,
      'params': params
          .map((p) => {'name': p.name, 'shape': p.shape, 'data': p.data})
          .toList(),
    };
    return const JsonEncoder.withIndent('  ').convert(map);
  }

  double _activate(double x) {
    switch (activation) {
      case 'tanh':
        final e = math.exp(2 * x);
        return (e - 1) / (e + 1);
      case 'sigmoid':
        return 1 / (1 + math.exp(-x));
      default: // relu
        return x > 0 ? x : 0;
    }
  }

  /// Forward pass on one raw feature row. Returns display outputs:
  /// logits for classification, un-standardized values for regression.
  List<double> predict(List<double> row) {
    if (row.length != featureNames.length) {
      throw FormatException(
          'Expected ${featureNames.length} features $featureNames, got ${row.length} values');
    }
    var current = List<double>.generate(
        row.length, (i) => (row[i] - mean[i]) / std[i]);
    final layers = sizes.length - 1;
    for (var layer = 0; layer < layers; layer++) {
      final weight = params[layer * 2];
      final bias = params[layer * 2 + 1];
      final inDim = sizes[layer];
      final outDim = sizes[layer + 1];
      final next = List<double>.filled(outDim, 0);
      for (var j = 0; j < outDim; j++) {
        var sum = bias.data[j];
        for (var i = 0; i < inDim; i++) {
          sum += current[i] * weight.data[i * outDim + j];
        }
        next[j] = layer == layers - 1 ? sum : _activate(sum);
      }
      current = next;
    }
    if (!classification && targetMean.length == current.length) {
      current = List<double>.generate(
          current.length, (i) => current[i] * targetStd[i] + targetMean[i]);
    }
    return current;
  }

  /// Softmax probabilities for classification.
  List<double> probabilities(List<double> row) {
    final logits = predict(row);
    final max = logits.reduce(math.max);
    final exps = logits.map((x) => math.exp(x - max)).toList();
    final sum = exps.fold(0.0, (a, b) => a + b);
    return exps.map((e) => e / sum).toList();
  }

  int predictedClass(List<double> row) {
    final probs = probabilities(row);
    var best = 0;
    for (var i = 1; i < probs.length; i++) {
      if (probs[i] > probs[best]) best = i;
    }
    return best;
  }
}
