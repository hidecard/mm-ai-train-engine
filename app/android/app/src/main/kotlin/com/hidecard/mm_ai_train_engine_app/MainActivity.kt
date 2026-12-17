package com.hidecard.mm_ai_train_engine_app

import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        // First-party storage channel (see lib/library.dart):
        // returns the app-private files directory, where the model
        // library and settings persist. No path_provider dependency.
        MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            "mm_ai_train_engine/storage"
        ).setMethodCallHandler { call, result ->
            if (call.method == "getAppDocumentsDir") {
                result.success(filesDir.absolutePath)
            } else {
                result.notImplemented()
            }
        }
    }
}
