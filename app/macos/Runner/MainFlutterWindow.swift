import Cocoa
import FlutterMacOS

class MainFlutterWindow: NSWindow {
  override func awakeFromNib() {
    let flutterViewController = FlutterViewController()
    let windowFrame = self.frame
    self.contentViewController = flutterViewController
    self.setFrame(windowFrame, display: true)

    RegisterGeneratedPlugins(registry: flutterViewController)

    // First-party storage channel (see lib/library.dart): returns
    // the app's Application Support directory, where the model
    // library and settings persist. No path_provider dependency.
    let storageChannel = FlutterMethodChannel(
      name: "mm_ai_train_engine/storage",
      binaryMessenger: flutterViewController.engine.binaryMessenger)
    storageChannel.setMethodCallHandler { call, result in
      guard call.method == "getAppDocumentsDir" else {
        result(FlutterMethodNotImplemented)
        return
      }
      let fileManager = FileManager.default
      guard
        let base = fileManager.urls(
          for: .applicationSupportDirectory, in: .userDomainMask
        ).first
      else {
        result(nil)
        return
      }
      let bundleId = Bundle.main.bundleIdentifier ?? "MmAiTrainEngine"
      let dir = base.appendingPathComponent(bundleId)
      try? fileManager.createDirectory(
        at: dir, withIntermediateDirectories: true)
      result(dir.path)
    }

    super.awakeFromNib()
  }
}
