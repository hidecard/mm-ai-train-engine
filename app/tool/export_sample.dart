/// Trains the bundled sample CSV with the pure-Dart trainer and writes the
/// exported model JSON to the path given as argv[0]. Used to verify that
/// app-exported models load in the Rust CLI:
///   dart tool/export_sample.dart /tmp/app-model.json
///   mm-ai-train predict --model /tmp/app-model.json --input "-2,-2"
import 'dart:io';

import '../lib/trainer.dart';

void main(List<String> args) {
  final outPath = args.isEmpty ? 'app-model.json' : args[0];
  final csv = File('assets/sample.csv').readAsStringSync();
  final trainer = Trainer.fromCsv(
    parseCsv(csv),
    const TrainConfig(
      classification: true,
      labelColumn: 'label',
      customClasses: ['alpha', 'beta', 'gamma'],
      hidden: [16, 8],
      epochs: 60,
    ),
  );
  EpochResult? last;
  for (var e = 0; e < 60; e++) {
    last = trainer.trainEpoch();
  }
  final model =
      trainer.toModel(finalLoss: last!.loss, finalAccuracy: last.accuracy);
  File(outPath).writeAsStringSync(model.toJsonString());
  stdout.writeln(
      'dart-trained loss=${last.loss} accuracy=${last.accuracy} -> $outPath');
}
