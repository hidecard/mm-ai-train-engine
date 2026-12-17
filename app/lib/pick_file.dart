/// Picking/saving text files (CSV for training, model JSON for the bot).
///
/// The UI depends only on [TextFilePicker]/[TextFileSaver], so widget
/// tests can inject fakes and never touch a platform channel. The default implementation
/// uses file_picker and reads the file's bytes (`withData`), which works
/// the same on Android (Storage Access Framework, no storage permission
/// needed), desktop, and web — no file path is ever required.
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
