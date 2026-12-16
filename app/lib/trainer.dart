/// Pure-Dart on-device trainer mirroring the Rust engine: MLP
/// forward/backward, Adam optimizer, feature/target standardization,
/// seeded init. No fake progress — every epoch really trains.
library;

import 'dart:math' as math;

import 'model.dart';

/// Deterministic xorshift64* RNG (same family as the Rust engine).
class Rng {
  Rng(int seed) : _state = seed == 0 ? 0x9E3779B97F4A7C15 : seed;
  int _state;
  double? _spare;

  int nextInt() {
    var x = _state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    _state = x;
    return x * 0x2545F4914F6CDD1D;
  }

  double nextDouble() => (nextInt() >>> 40) / (1 << 24);

  double normal() {
    if (_spare != null) {
      final v = _spare!;
      _spare = null;
      return v;
    }
    final u1 = math.max(nextDouble(), 1e-12);
    final u2 = nextDouble();
    final r = math.sqrt(-2 * math.log(u1));
    final theta = 2 * math.pi * u2;
    _spare = r * math.sin(theta);
    return r * math.cos(theta);
  }

  void shuffle(List<int> list) {
    for (var i = list.length - 1; i > 0; i--) {
      final j = nextInt().abs() % (i + 1);
      final tmp = list[i];
      list[i] = list[j];
      list[j] = tmp;
    }
  }
}

class CsvTable {
  CsvTable(this.header, this.rows);
  final List<String> header;
  final List<List<String>> rows;
}

/// CSV parser: header row, quoted fields, CRLF. Throws [FormatException]
/// with line numbers on malformed input.
CsvTable parseCsv(String text) {
  final records = <List<String>>[];
  var record = <String>[];
  var field = StringBuffer();
  var inQuotes = false;
  var quoted = false;
  final chars = text.replaceFirst('\uFEFF', '').split('');
  var i = 0;
  void endField() {
    record.add(quoted ? field.toString() : field.toString().trim());
    field = StringBuffer();
    quoted = false;
  }

  void endRecord() {
    endField();
    if (!(record.length == 1 && record[0].isEmpty)) {
      records.add(record);
    }
    record = <String>[];
  }

  while (i < chars.length) {
    final c = chars[i];
    if (inQuotes) {
      if (c == '"') {
        if (i + 1 < chars.length && chars[i + 1] == '"') {
          field.write('"');
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field.write(c);
      }
    } else if (c == '"' && field.toString().trim().isEmpty && !quoted) {
      inQuotes = true;
      quoted = true;
      field.clear();
    } else if (c == ',') {
      endField();
    } else if (c == '\n' || c == '\r') {
      if (c == '\r' && i + 1 < chars.length && chars[i + 1] == '\n') i++;
      endRecord();
    } else {
      field.write(c);
    }
    i++;
  }
  if (inQuotes) {
    throw const FormatException('CSV: unterminated quoted field');
  }
  if (field.isNotEmpty || record.isNotEmpty) endRecord();
  if (records.length < 2) {
    throw const FormatException(
        'CSV: need a header row and at least one data row');
  }
  final header = records.first;
  for (var r = 1; r < records.length; r++) {
    if (records[r].length != header.length) {
      throw FormatException(
          'CSV line ${r + 1}: expected ${header.length} fields, got ${records[r].length}');
    }
  }
  return CsvTable(header, records.sublist(1));
}

class TrainConfig {
  const TrainConfig({
    required this.classification,
    required this.labelColumn,
    this.customClasses = const [],
    this.outputNames = const [],
    this.hidden = const [16],
    this.epochs = 60,
    this.learningRate = 0.01,
    this.batchSize = 32,
    this.seed = 42,
    this.activation = 'relu',
  });
  final bool classification;
  final String labelColumn;
  final List<String> customClasses;
  final List<String> outputNames;
  final List<int> hidden;
  final int epochs;
  final double learningRate;
  final int batchSize;
  final int seed;
  final String activation;
}

class EpochResult {
  EpochResult(this.epoch, this.loss, this.accuracy);
  final int epoch;
  final double loss;
  final double? accuracy;
}

/// Stateful trainer so the UI can run epochs in chunks and stay responsive.
class Trainer {
  Trainer._(this.config, this.featureNames, this.classNames, this.outputNames,
      this._inputs, this._labels, this._targets, this._mean, this._std,
      this._targetMean, this._targetStd, this.sizes, this._rng) {
    _initWeights();
  }

  final TrainConfig config;
  final List<String> featureNames;
  final List<String> classNames;
  final List<String> outputNames;
  final List<List<double>> _inputs; // standardized
  final List<int> _labels;
  final List<List<double>> _targets; // standardized (regression)
  final List<double> _mean;
  final List<double> _std;
  final List<double> _targetMean;
  final List<double> _targetStd;
  final List<int> sizes;
  final Rng _rng;

  late List<List<double>> _weights; // per layer flat [in*out]
  late List<List<double>> _biases;
  late List<List<double>> _mW, _vW, _mB, _vB;
  int _step = 0;
  int epoch = 0;

  int get sampleCount => _inputs.length;

  factory Trainer.fromCsv(CsvTable table, TrainConfig config) {
    final labelIdx = table.header.indexOf(config.labelColumn);
    if (labelIdx < 0) {
      throw FormatException(
          'Label column "${config.labelColumn}" not in header ${table.header}');
    }
    final featureIdx = <int>[
      for (var i = 0; i < table.header.length; i++)
        if (i != labelIdx) i
    ];
    if (featureIdx.isEmpty) {
      throw const FormatException('CSV: no feature columns');
    }
    final featureNames = featureIdx.map((i) => table.header[i]).toList();
    final rawInputs = <List<double>>[];
    for (var r = 0; r < table.rows.length; r++) {
      final row = <double>[];
      for (final idx in featureIdx) {
        final value = double.tryParse(table.rows[r][idx]);
        if (value == null || !value.isFinite) {
          throw FormatException(
              'CSV line ${r + 2}: column "${table.header[idx]}" value "${table.rows[r][idx]}" is not a number');
        }
        row.add(value);
      }
      rawInputs.add(row);
    }
    final (mean, std) = _stats(rawInputs);
    final inputs = rawInputs
        .map((row) => List<double>.generate(
            row.length, (i) => (row[i] - mean[i]) / std[i]))
        .toList();

    var classNames = <String>[];
    var labels = <int>[];
    var outputNames = <String>[];
    var targets = <List<double>>[];
    var targetMean = <double>[];
    var targetStd = <double>[];
    int outputDim;
    if (config.classification) {
      final rawLabels = table.rows.map((r) => r[labelIdx].trim()).toList();
      if (config.customClasses.isNotEmpty) {
        classNames = List.of(config.customClasses);
        for (final raw in rawLabels) {
          final id = classNames.indexOf(raw);
          if (id < 0) {
            // Numeric labels: rename by index if in range.
            final numeric = int.tryParse(raw);
            if (numeric != null && numeric >= 0 && numeric < classNames.length) {
              labels.add(numeric);
            } else {
              throw FormatException(
                  'Data class "$raw" is not in custom classes $classNames');
            }
          } else {
            labels.add(id);
          }
        }
      } else {
        for (final raw in rawLabels) {
          var id = classNames.indexOf(raw);
          if (id < 0) {
            classNames.add(raw);
            id = classNames.length - 1;
          }
          labels.add(id);
        }
      }
      if (classNames.length < 2) {
        throw const FormatException('Need at least 2 classes to train');
      }
      outputDim = classNames.length;
    } else {
      final rawTargets = <List<double>>[];
      for (var r = 0; r < table.rows.length; r++) {
        final value = double.tryParse(table.rows[r][labelIdx]);
        if (value == null || !value.isFinite) {
          throw FormatException(
              'CSV line ${r + 2}: target "${table.rows[r][labelIdx]}" is not a number');
        }
        rawTargets.add([value]);
      }
      final stats = _stats(rawTargets);
      targetMean = stats.$1;
      targetStd = stats.$2;
      targets = rawTargets
          .map((row) => [(row[0] - targetMean[0]) / targetStd[0]])
          .toList();
      outputNames = config.outputNames.isNotEmpty
          ? List.of(config.outputNames)
          : [config.labelColumn];
      if (outputNames.length != 1) {
        throw FormatException(
            'Output names ${outputNames.length} != target values 1 (app trains single-output regression; CLI supports multi-output)');
      }
      outputDim = 1;
    }
    final sizes = [featureNames.length, ...config.hidden, outputDim];
    return Trainer._(config, featureNames, classNames, outputNames, inputs,
        labels, targets, mean, std, targetMean, targetStd, sizes,
        Rng(config.seed));
  }

  static (List<double>, List<double>) _stats(List<List<double>> rows) {
    final dim = rows.first.length;
    final mean = List<double>.filled(dim, 0);
    for (final row in rows) {
      for (var i = 0; i < dim; i++) {
        mean[i] += row[i] / rows.length;
      }
    }
    final variance = List<double>.filled(dim, 0);
    for (final row in rows) {
      for (var i = 0; i < dim; i++) {
        variance[i] += (row[i] - mean[i]) * (row[i] - mean[i]) / rows.length;
      }
    }
    final std = variance.map((v) {
      final s = math.sqrt(v);
      return s < 1e-8 ? 1.0 : s;
    }).toList();
    return (mean, std);
  }

  void _initWeights() {
    _weights = [];
    _biases = [];
    for (var layer = 0; layer < sizes.length - 1; layer++) {
      final fanIn = sizes[layer];
      final fanOut = sizes[layer + 1];
      final std = config.activation == 'relu'
          ? math.sqrt(2 / fanIn)
          : math.sqrt(2 / (fanIn + fanOut));
      _weights.add(List<double>.generate(
          fanIn * fanOut, (_) => _rng.normal() * std));
      _biases.add(List<double>.filled(fanOut, 0));
    }
    _mW = _weights.map((w) => List<double>.filled(w.length, 0)).toList();
    _vW = _weights.map((w) => List<double>.filled(w.length, 0)).toList();
    _mB = _biases.map((b) => List<double>.filled(b.length, 0)).toList();
    _vB = _biases.map((b) => List<double>.filled(b.length, 0)).toList();
  }

  double _activate(double x) {
    switch (config.activation) {
      case 'tanh':
        final e = math.exp(2 * x);
        return (e - 1) / (e + 1);
      case 'sigmoid':
        return 1 / (1 + math.exp(-x));
      default:
        return x > 0 ? x : 0;
    }
  }

  double _activateDeriv(double pre, double post) {
    switch (config.activation) {
      case 'tanh':
        return 1 - post * post;
      case 'sigmoid':
        return post * (1 - post);
      default:
        return pre > 0 ? 1 : 0;
    }
  }

  /// Forward pass returning (pre-activations, activations) per layer.
  (List<List<double>>, List<List<double>>) _forward(List<double> input) {
    final pres = <List<double>>[];
    final acts = <List<double>>[input];
    var current = input;
    for (var layer = 0; layer < sizes.length - 1; layer++) {
      final inDim = sizes[layer];
      final outDim = sizes[layer + 1];
      final pre = List<double>.filled(outDim, 0);
      for (var j = 0; j < outDim; j++) {
        var sum = _biases[layer][j];
        for (var i = 0; i < inDim; i++) {
          sum += current[i] * _weights[layer][i * outDim + j];
        }
        pre[j] = sum;
      }
      pres.add(pre);
      final isLast = layer == sizes.length - 2;
      current = isLast ? pre : pre.map(_activate).toList();
      acts.add(current);
    }
    return (pres, acts);
  }

  /// Train one epoch (mini-batches, shuffled). Returns epoch metrics.
  EpochResult trainEpoch() {
    epoch++;
    final order = List<int>.generate(_inputs.length, (i) => i);
    _rng.shuffle(order);
    var totalLoss = 0.0;
    var correct = 0;
    for (var start = 0; start < order.length; start += config.batchSize) {
      final batch = order.sublist(
          start, math.min(start + config.batchSize, order.length));
      final gradW =
          _weights.map((w) => List<double>.filled(w.length, 0)).toList();
      final gradB =
          _biases.map((b) => List<double>.filled(b.length, 0)).toList();
      for (final index in batch) {
        final (pres, acts) = _forward(_inputs[index]);
        final output = acts.last;
        final outDim = sizes.last;
        final delta = List<double>.filled(outDim, 0);
        if (config.classification) {
          final maxLogit = output.reduce(math.max);
          final exps = output.map((x) => math.exp(x - maxLogit)).toList();
          final sumExp = exps.fold(0.0, (a, b) => a + b);
          final probs = exps.map((e) => e / sumExp).toList();
          totalLoss += -math.log(math.max(probs[_labels[index]], 1e-12));
          var best = 0;
          for (var j = 1; j < outDim; j++) {
            if (probs[j] > probs[best]) best = j;
          }
          if (best == _labels[index]) correct++;
          for (var j = 0; j < outDim; j++) {
            delta[j] =
                (probs[j] - (j == _labels[index] ? 1 : 0)) / batch.length;
          }
        } else {
          var sampleLoss = 0.0;
          for (var j = 0; j < outDim; j++) {
            final diff = output[j] - _targets[index][j];
            sampleLoss += diff * diff / outDim;
            delta[j] = 2 * diff / (outDim * batch.length);
          }
          totalLoss += sampleLoss;
        }
        // Backprop through layers.
        var currentDelta = delta;
        for (var layer = sizes.length - 2; layer >= 0; layer--) {
          final inDim = sizes[layer];
          final outDimL = sizes[layer + 1];
          for (var i = 0; i < inDim; i++) {
            for (var j = 0; j < outDimL; j++) {
              gradW[layer][i * outDimL + j] +=
                  acts[layer][i] * currentDelta[j];
            }
          }
          for (var j = 0; j < outDimL; j++) {
            gradB[layer][j] += currentDelta[j];
          }
          if (layer > 0) {
            final prevDelta = List<double>.filled(inDim, 0);
            for (var i = 0; i < inDim; i++) {
              var sum = 0.0;
              for (var j = 0; j < outDimL; j++) {
                sum += _weights[layer][i * outDimL + j] * currentDelta[j];
              }
              prevDelta[i] =
                  sum * _activateDeriv(pres[layer - 1][i], acts[layer][i]);
            }
            currentDelta = prevDelta;
          }
        }
      }
      _adamStep(gradW, gradB);
    }
    return EpochResult(
      epoch,
      totalLoss / _inputs.length,
      config.classification ? correct / _inputs.length : null,
    );
  }

  void _adamStep(List<List<double>> gradW, List<List<double>> gradB) {
    _step++;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    final bc1 = 1 - math.pow(beta1, _step);
    final bc2 = 1 - math.pow(beta2, _step);
    void update(List<List<double>> params, List<List<double>> grads,
        List<List<double>> m, List<List<double>> v) {
      for (var layer = 0; layer < params.length; layer++) {
        for (var i = 0; i < params[layer].length; i++) {
          final g = grads[layer][i];
          m[layer][i] = beta1 * m[layer][i] + (1 - beta1) * g;
          v[layer][i] = beta2 * v[layer][i] + (1 - beta2) * g * g;
          final mHat = m[layer][i] / bc1;
          final vHat = v[layer][i] / bc2;
          params[layer][i] -=
              config.learningRate * mHat / (math.sqrt(vHat) + eps);
        }
      }
    }

    update(_weights, gradW, _mW, _vW);
    update(_biases, gradB, _mB, _vB);
  }

  /// Snapshot the current weights as an exportable model.
  MmModel toModel({required double finalLoss, double? finalAccuracy}) {
    final params = <Param>[];
    for (var layer = 0; layer < sizes.length - 1; layer++) {
      params.add(Param('layer$layer.weight', [sizes[layer], sizes[layer + 1]],
          List.of(_weights[layer])));
      params.add(
          Param('layer$layer.bias', [sizes[layer + 1]], List.of(_biases[layer])));
    }
    return MmModel(
      classification: config.classification,
      activation: config.activation,
      sizes: List.of(sizes),
      featureNames: featureNames,
      labelName: config.labelColumn,
      classNames: classNames,
      outputNames: outputNames,
      mean: _mean,
      std: _std,
      targetMean: _targetMean,
      targetStd: _targetStd,
      finalLoss: finalLoss,
      finalAccuracy: finalAccuracy,
      params: params,
    );
  }
}
