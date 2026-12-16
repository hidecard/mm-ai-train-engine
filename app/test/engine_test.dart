import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/model.dart';
import 'package:mm_ai_train_engine_app/trainer.dart';

void main() {
  group('CSV parsing', () {
    test('parses header, rows, CRLF and quoted fields', () {
      final table = parseCsv('x1,x2,label\r\n"1,5",2,cat\r\n3,4,dog\r\n');
      expect(table.header, ['x1', 'x2', 'label']);
      expect(table.rows.length, 2);
      expect(table.rows[0][0], '1,5');
    });

    test('ragged rows are a clear error', () {
      expect(() => parseCsv('x1,x2,label\n1,2\n'), throwsFormatException);
    });
  });

  group('Dart trainer', () {
    test('loss decreases and accuracy reaches threshold (seeded)', () {
      final csv = StringBuffer('x1,x2,label\n');
      for (var i = 0; i < 30; i++) {
        final j = (i % 5) * 0.1;
        csv.writeln('${-2 + j},${-2 - j},cat');
        csv.writeln('${2 - j},${2 + j},dog');
      }
      final trainer = Trainer.fromCsv(
        parseCsv(csv.toString()),
        const TrainConfig(
          classification: true,
          labelColumn: 'label',
          customClasses: ['cat', 'dog'],
          hidden: [16],
          epochs: 60,
        ),
      );
      final first = trainer.trainEpoch();
      var last = first;
      for (var e = 1; e < 60; e++) {
        last = trainer.trainEpoch();
      }
      expect(last.loss, lessThan(first.loss / 5),
          reason: 'loss ${first.loss} -> ${last.loss}');
      expect(last.accuracy, greaterThan(0.95));
      final model = trainer.toModel(
          finalLoss: last.loss, finalAccuracy: last.accuracy);
      expect(model.classNames, ['cat', 'dog']);
      expect(model.classNames[model.predictedClass([-2, -2])], 'cat');
      expect(model.classNames[model.predictedClass([2, 2])], 'dog');
    });

    test('regression with output name learns', () {
      final csv = StringBuffer('size,rooms,price\n');
      for (var i = 0; i < 60; i++) {
        final size = 50.0 + i * 2;
        final rooms = (i % 5) + 1;
        csv.writeln('$size,$rooms,${size * 2 + rooms * 30}');
      }
      final trainer = Trainer.fromCsv(
        parseCsv(csv.toString()),
        const TrainConfig(
          classification: false,
          labelColumn: 'price',
          outputNames: ['price'],
          hidden: [16],
          epochs: 80,
        ),
      );
      final first = trainer.trainEpoch();
      var last = first;
      for (var e = 1; e < 80; e++) {
        last = trainer.trainEpoch();
      }
      expect(last.loss, lessThan(first.loss / 10));
      final model = trainer.toModel(finalLoss: last.loss);
      expect(model.outputNames, ['price']);
      // True price for size=100, rooms=3 is 290.
      expect(model.predict([100, 3]).first, closeTo(290, 25));
    });

    test('exported JSON has the Rust CLI schema and round-trips', () {
      final trainer = Trainer.fromCsv(
        parseCsv('x,label\n-2,cat\n-1,cat\n2,dog\n3,dog\n'),
        const TrainConfig(classification: true, labelColumn: 'label'),
      );
      for (var e = 0; e < 20; e++) {
        trainer.trainEpoch();
      }
      final model = trainer.toModel(finalLoss: 0.1, finalAccuracy: 1);
      final json = model.toJsonString();
      expect(json, contains('"format": "mm-ai-train-engine-model"'));
      expect(json, contains('"class_names"'));
      expect(json, contains('"target_standardization"'));
      final restored = MmModel.fromJsonString(json);
      expect(restored.predict([2]), model.predict([2]));
    });
  });

  group('inference matches Rust CLI', () {
    // Bundled sample model was trained/exported by the Rust CLI from
    // examples/sample.csv. Expected probabilities below are the exact
    // `mm-ai-train predict --format json` outputs for these inputs.
    test('bundled sample model predictions equal Rust outputs', () {
      final text = File('assets/sample_model.json').readAsStringSync();
      final model = MmModel.fromJsonString(text);
      expect(model.classNames, ['alpha', 'beta', 'gamma']);
      final cases = <(List<double>, List<double>)>[
        ([-2, -2], [0.999913, 0.000011, 0.000077]),
        ([2, -1], [0.001315, 0.998681, 0.000003]),
        ([0, 2.5], [0.000316, 0.0, 0.999684]),
      ];
      for (final (input, expected) in cases) {
        final probs = model.probabilities(input);
        for (var i = 0; i < 3; i++) {
          expect(probs[i], closeTo(expected[i], 1e-5),
              reason: 'input $input class $i');
        }
      }
    });

    test('invalid model JSON is an error, not a fake model', () {
      expect(() => MmModel.fromJsonString('not json'), throwsFormatException);
      expect(() => MmModel.fromJsonString('{"format": "other"}'),
          throwsFormatException);
    });
  });
}
