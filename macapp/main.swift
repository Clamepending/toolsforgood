// Checklist for Mac: a native window around the local Checklist server.
//
// The bundle carries the Python app (Resources/app) and a uv binary (Resources/bin/uv).
// On first launch uv installs Python + libraries into ~/Library/Application Support/Checklist,
// then the server downloads the vision model (~5.6 GB) while the UI is already usable.
// The agent talks to the hosted relay, so no API key ships in the app.

import Cocoa
import WebKit

final class AppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var server: Process?
    var port: Int = 0
    var appLoaded = false
    var started = Date()
    var pollTimer: Timer?
    let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("Checklist", isDirectory: true)
    var logURL: URL { support.appendingPathComponent("server.log") }

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildMenu()
        let config = WKWebViewConfiguration()
        config.mediaTypesRequiringUserActionForPlayback = []
        web = WKWebView(frame: .zero, configuration: config)
        web.uiDelegate = self
        web.navigationDelegate = self
        web.setValue(false, forKey: "drawsBackground")

        // Title bar sits above the page (so the page never runs under the window buttons) but is
        // transparent over a background that matches the page, so it reads as one surface.
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1320, height: 840),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "Checklist"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = false
        window.backgroundColor = NSColor(name: nil) { appearance in
            appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
                ? NSColor.black : NSColor(srgbRed: 0xf5 / 255.0, green: 0xf5 / 255.0, blue: 0xf7 / 255.0, alpha: 1)
        }
        window.minSize = NSSize(width: 760, height: 520)
        window.contentView = web
        window.center()
        window.setFrameAutosaveName("ChecklistMain")
        window.makeKeyAndOrderFront(nil)

        if let loading = Bundle.main.url(forResource: "loading", withExtension: "html") {
            web.loadFileURL(loading, allowingReadAccessTo: loading.deletingLastPathComponent())
        }
        startServer()
    }

    // getUserMedia in the page: allow the camera for our own local server only.
    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        decisionHandler(origin.host == "127.0.0.1" && type == .camera ? .grant : .deny)
    }

    // Links to other sites (e.g. GitHub) open in the default browser.
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if let url = action.request.url, let host = url.host, host != "127.0.0.1", url.scheme?.hasPrefix("http") == true {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func startServer() {
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        port = freePort()
        let res = Bundle.main.resourceURL!
        let p = Process()
        p.executableURL = res.appendingPathComponent("bin/uv")
        p.currentDirectoryURL = res.appendingPathComponent("app")  // so `python -m stepcheck.server` finds the package
        p.arguments = ["run", "--project", res.appendingPathComponent("app").path,
                       "--frozen", "--no-default-groups", "--quiet",
                       "python", "-m", "stepcheck.server", "--port", "\(port)", "--exit-with-parent"]
        var env = ProcessInfo.processInfo.environment
        for key in ["OPENROUTER_API_KEY", "GROQ_API_KEY", "STEPCHECK_AGENT_URL", "VIRTUAL_ENV", "PYTHONPATH"] {
            env.removeValue(forKey: key)  // always use the hosted relay
        }
        env["UV_PROJECT_ENVIRONMENT"] = support.appendingPathComponent("venv").path
        env["UV_PYTHON_INSTALL_DIR"] = support.appendingPathComponent("python").path
        env["UV_CACHE_DIR"] = support.appendingPathComponent("cache").path
        env["UV_PYTHON_PREFERENCE"] = "only-managed"
        env["HF_HOME"] = support.appendingPathComponent("huggingface").path
        env["PYTHONUNBUFFERED"] = "1"
        p.environment = env
        if let log = FileHandle(forWritingAtPath: logURL.path) {
            p.standardOutput = log
            p.standardError = log
        }
        p.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async { self?.serverExited(code: proc.terminationStatus) }
        }
        do {
            try p.run()
            server = p
        } catch {
            showSetup("Couldn't start", "The bundled installer failed to launch: \(error.localizedDescription)", error: true)
            return
        }
        started = Date()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in self?.poll() }
    }

    func poll() {
        guard !appLoaded else { return }
        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/status")!)
        req.timeoutInterval = 0.8
        URLSession.shared.dataTask(with: req) { [weak self] data, _, _ in
            DispatchQueue.main.async {
                guard let self = self, !self.appLoaded else { return }
                if data != nil {
                    self.appLoaded = true
                    self.pollTimer?.invalidate()
                    self.web.load(URLRequest(url: URL(string: "http://127.0.0.1:\(self.port)/")!))
                } else {
                    let secs = Int(Date().timeIntervalSince(self.started))
                    let firstRun = !FileManager.default.fileExists(atPath: self.support.appendingPathComponent("venv/pyvenv.cfg").path)
                    if firstRun {
                        self.showSetup("Setting up Checklist",
                                       "Installing Python and the vision libraries. This only happens once and takes a few minutes. (\(secs)s)")
                    } else {
                        self.showSetup("Starting", "Starting the local server… (\(secs)s)")
                    }
                }
            }
        }.resume()
    }

    func serverExited(code: Int32) {
        pollTimer?.invalidate()
        if NSApp.isRunning, window != nil {
            let tail = (try? String(contentsOf: logURL, encoding: .utf8))?.split(separator: "\n").suffix(6).joined(separator: "\n") ?? ""
            showSetup("Checklist stopped", "The local server exited (code \(code)). Quit and reopen to try again.\n\n\(tail)", error: true)
            appLoaded = false
        }
    }

    func showSetup(_ title: String, _ detail: String, error: Bool = false) {
        let js = "window.setStatus && setStatus(\(jsString(title)), \(jsString(detail)), \(error))"
        web.evaluateJavaScript(js, completionHandler: nil)
    }

    func jsString(_ s: String) -> String {
        let data = try! JSONSerialization.data(withJSONObject: [s])
        let arr = String(data: data, encoding: .utf8)!
        return String(arr.dropFirst().dropLast())
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        if let p = server, p.isRunning {
            p.terminate()  // uv forwards SIGTERM to the server; --exit-with-parent covers the rest
        }
    }

    func freePort() -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        addr.sin_port = 0
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, len) }
        }
        _ = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &len) }
        }
        let p = Int(UInt16(bigEndian: addr.sin_port))
        return p > 0 ? p : 8765
    }

    func buildMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem(); main.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About Checklist", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Show Data Folder", action: #selector(showData), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Hide Checklist", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(withTitle: "Quit Checklist", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu

        let editItem = NSMenuItem(); main.addItem(editItem)
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = edit

        let viewItem = NSMenuItem(); main.addItem(viewItem)
        let view = NSMenu(title: "View")
        view.addItem(withTitle: "Reload", action: #selector(reload), keyEquivalent: "r")
        view.addItem(withTitle: "Enter Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        viewItem.submenu = view

        let winItem = NSMenuItem(); main.addItem(winItem)
        let win = NSMenu(title: "Window")
        win.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        win.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        winItem.submenu = win
        NSApp.mainMenu = main
    }

    @objc func reload() { if appLoaded { web.reload() } else { poll() } }
    @objc func showData() { NSWorkspace.shared.activateFileViewerSelecting([support]) }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.activate(ignoringOtherApps: true)
app.run()
