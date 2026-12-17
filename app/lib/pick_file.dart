/// Picking/saving files (CSV for training, model JSON for the bot,
/// GGUF text models for chat).
///
/// The UI depends only on [TextFilePicker]/[BytesFilePicker]/
/// [TextFileSaver], so widget tests can inject fakes and never touch
/// a platform channel. The default implementations use file_picker
/// and read the file's bytes (`withData`), which works the same on
/// Android (Storage Access Framework, no storage permission needed),
/// desktop, and web — no file path is ever required.
library;

import 'dart:convert';
import 'dart:typed_data';

import 'package:file_picker/file_picker.dart';

/// A picked file's name and decoded text contents.
class PickedTextFile {
  const PickedTextFile({required this.name, required this.text});

  final String name;
  final String text;
}

/// Picks one file with one of [extensions] (without dots, e.g. `csv`).
///
/// Returns `null` when the user cancels. Throws on a real failure
/// (picker error, unreadable or non-UTF-8 contents) so the caller can
/// show the message instead of crashing.
typedef TextFilePicker =
    Future<PickedTextFile?> Function({required List<String> extensions});

/// Default [TextFilePicker] backed by file_picker.
Future<PickedTextFile?> pickTextFileWithFilePicker({
  required List<String> extensions,
}) async {
  final result = await FilePicker.platform.pickFiles(
    type: FileType.custom,
    allowedExtensions: extensions,
    allowMultiple: false,
    // Bytes, not a path: Android SAF picks may have no real path, and
    // reading bytes works identically on every platform.
    withData: true,
  );
  if (result == null || result.files.isEmpty) return null; // cancelled
  final file = result.files.single;
  final bytes = file.bytes;
  if (bytes == null) {
    throw FormatException('Could not read "${file.name}"');
  }
  // Strict UTF-8: a binary/wrong file is a clear error, not garbled data.
  // Strip a UTF-8 BOM (common in spreadsheet-exported CSVs) so it does
  // not end up glued to the first header name.
  var text = utf8.decode(bytes);
  if (text.startsWith('\uFEFF')) text = text.substring(1);
  return PickedTextFile(name: file.name, text: text);
}

/// A picked binary file's name and raw contents (a `.gguf` model).
class PickedBytesFile {
  const PickedBytesFile({required this.name, required this.bytes});

  final String name;
  final Uint8List bytes;
}

/// Picks one binary file with one of [extensions] (without dots,
/// e.g. `gguf`), returning its raw bytes.
///
/// Returns `null` when the user cancels. Throws on a real failure
/// (picker error, unreadable contents) so the caller can show the
/// message instead of crashing.
typedef BytesFilePicker =
    Future<PickedBytesFile?> Function({required List<String> extensions});

/// Default [BytesFilePicker] backed by file_picker. Bytes, not a
/// path, for the same reason as [pickTextFileWithFilePicker]: the
/// Rust engine consumes the GGUF bytes directly, so no file path or
/// storage permission is ever needed.
Future<PickedBytesFile?> pickBytesFileWithFilePicker({
  required List<String> extensions,
}) async {
  final result = await FilePicker.platform.pickFiles(
    type: FileType.custom,
    allowedExtensions: extensions,
    allowMultiple: false,
    withData: true,
  );
  if (result == null || result.files.isEmpty) return null; // cancelled
  final file = result.files.single;
  final bytes = file.bytes;
  if (bytes == null) {
    throw FormatException('Could not read "${file.name}"');
  }
  return PickedBytesFile(name: file.name, bytes: bytes);
}

/// Saves [text] to a file the user chooses, suggesting [fileName].
///
/// Returns the saved path (or a platform URI string on Android), or
/// `null` when the user cancels. Throws on a real failure so the
/// caller can show the message instead of crashing.
typedef TextFileSaver =
    Future<String?> Function({required String fileName, required String text});

/// Default [TextFileSaver] backed by file_picker's save dialog.
///
/// Bytes are always passed: Android/iOS require them (the platform
/// writes the file through the Storage Access Framework), and the
/// desktop implementations write them to the chosen path too.
Future<String?> saveTextFileWithFilePicker({
  required String fileName,
  required String text,
}) {
  return FilePicker.platform.saveFile(
    dialogTitle: 'Save model JSON',
    fileName: fileName,
    type: FileType.custom,
    allowedExtensions: const ['json'],
    bytes: Uint8List.fromList(utf8.encode(text)),
  );
}
