#include "app.hpp"
#include "page.hpp"
#include <httplib.h>
#include <mutex>
#if defined(__linux__) || defined(_WIN32)
#include <atomic>
#include <csignal>
#include <thread>
namespace {
std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
#ifdef _WIN32
BOOL WINAPI shutdownRequested(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT && event != CTRL_CLOSE_EVENT)
        return FALSE;
    stopping.store(true);
    // Returning from a close handler can terminate the process immediately.
    // Give the main thread time to drain workers and destroy the engine.
    if (event == CTRL_CLOSE_EVENT)
        Sleep(4500);
    return TRUE;
}
#else
void shutdownRequested(int) { stopping.store(true); }
#endif
} // namespace
#endif
static int execute(const Args &args) {
    Args directories;
    string models = "models";
    int port = 9880;
    for (size_t i = 0; i < args.size(); i++) {
        auto k = args[i];
        if (k == "--help") {
            cout << "gsv-server [--models DIR [--model-dir NAME=PATH]] [--port 9880]\n";
            return 0;
        }
        check(++i < args.size(), "Missing argument");
        if (k == "--model-dir")
            directories.push_back(args[i]);
        else if (k == "--models")
            models = args[i];
        else if (k == "--port")
            port = stoi(args[i]);
        else
            throw runtime_error("Unknown option " + k);
    }
    check(port >= 1 && port <= 65535, "Invalid port");
    Engine engine(models);
    engine.addModels(directories);
    httplib::Server server;
    server.new_task_queue = []() { return new httplib::ThreadPool(3, 8); };
    server.set_exception_handler([](const auto &, auto &res, exception_ptr) {
        cerr << "[gsv-server] Unhandled HTTP request failure" << endl;
        res.status = 500;
        res.set_content(R"({"error":"HTTP request failed"})", "application/json");
    });
    server.set_payload_max_length(64 * 1024 * 1024);
    server.set_read_timeout(30, 0);
    mutex active;
    string host = "127.0.0.1:" + to_string(port), local = "localhost:" + to_string(port);
    auto trusted = [&](const httplib::Request &req) {
        auto h = req.get_header_value("Host");
        return (h == host || h == local) && req.get_header_value("X-GSV-Client") == "1" &&
               (!req.has_header("Origin") || req.get_header_value("Origin") == "http://" + h);
    };
#if defined(__linux__) || defined(_WIN32)
    server.set_pre_routing_handler([](const auto &, auto &res) {
        if (!stopping.load())
            return httplib::Server::HandlerResponse::Unhandled;
        res.status = 503;
        return httplib::Server::HandlerResponse::Handled;
    });
#endif
    server.set_default_headers(
        {{"X-Content-Type-Options", "nosniff"},
         {"Cache-Control", "no-store"},
         {"Content-Security-Policy",
          "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; script-src 'self'; "
          "style-src 'unsafe-inline'; media-src 'self' blob:"}});
    server.Get("/", [](auto &, auto &res) { res.set_content(page, "text/html; charset=utf-8"); });
    server.Get("/app.js", [](auto &, auto &res) {
        res.set_content(javascript, "text/javascript; charset=utf-8");
    });
    server.Get("/status", [&](auto &req, auto &res) {
        if (!trusted(req)) {
            res.status = 403;
            return;
        }
        auto info = gsv_status(engine.ptr.get());
        if (!info) {
            res.status = 500;
            return;
        }
        res.set_content(info, "application/json");
    });
    server.Post(R"(/model/(load|unload)|/cancel)", [&](auto &req, auto &res) {
        if (!trusted(req)) {
            res.status = 403;
            return;
        }
        if (req.path == "/cancel") {
            gsv_cancel(engine.ptr.get());
            res.set_content("{}", "application/json");
            return;
        }
        unique_lock<mutex> lock(active, try_to_lock);
        if (!lock) {
            res.status = 429;
            return;
        }
        if (req.body.size() > 4096) {
            res.status = 413;
            return;
        }
        int rc = req.path == "/model/load" ? gsv_load(engine.ptr.get(), req.body.c_str())
                                           : gsv_unload(engine.ptr.get());
        if (rc) {
            res.status = 400;
            res.set_content(
                Json{{"error", gsv_error()}}.dump(-1, ' ', false, Json::error_handler_t::replace),
                "application/json");
            return;
        }
        res.set_content("{}", "application/json");
    });
    server.Get("/health", [](auto &, auto &res) {
        res.set_content(R"({"status":"ready","defaultBackend":"cpu"})", "application/json");
    });
    server.Get("/defaults",
               [](auto &, auto &res) { res.set_content(gsv_defaults(), "application/json"); });
    server.Post("/synthesize", [&](const httplib::Request &req, httplib::Response &res) {
        if (!trusted(req)) {
            res.status = 403;
            return;
        }
        unique_lock<mutex> lock(active, try_to_lock);
        if (!lock) {
            res.status = 429;
            res.set_content(R"({"error":"busy"})", "application/json");
            return;
        }
        try {
            const auto &form = req.form;
            check(form.get_file_count("reference") == 1 && form.get_file_count("extra") <= 16,
                  "Supply one reference WAV and up to 16 extra WAVs");
            Json o =
                form.has_field("options") ? Json::parse(form.get_field("options")) : Json::object();
            for (auto &[k, v] : form.fields)
                if (k != "options")
                    assignOption(o, k, v.content);
            Args clips = {form.get_file("reference").content};
            for (auto &item : form.get_files("extra"))
                clips.push_back(std::move(item.content));
            Output result(engine, o, clips);
            res.set_header("X-Seed", to_string(result.data.seed));
            res.set_header("X-Sample-Rate", to_string(result.data.rate));
            res.set_header("X-Reused", to_string(result.data.reused));
            res.set_header("X-Cache-Hits", to_string(result.data.hits));
            res.set_header("X-Cache-Evaluations", to_string(result.data.evaluations));
            const auto metrics = result.metrics(engine);
            res.set_header("X-Cache-Eligible", metrics.at("cacheEligible").dump());
            if (!metrics.at("cacheMinDrift").is_null())
                res.set_header("X-Cache-Min-Drift", metrics.at("cacheMinDrift").dump());
            res.set_content(static_cast<const char *>(result.data.wav.data), result.data.wav.size,
                            "audio/wav");
        } catch (const exception &ex) {
            res.status = 400;
            res.set_content(
                Json{{"error", ex.what()}}.dump(-1, ' ', false, Json::error_handler_t::replace),
                "application/json");
        }
    });
    cout << "Listening on http://127.0.0.1:" << port << "/" << endl;
#if defined(__linux__) || defined(_WIN32)
    // The controller observes the shutdown flag, cancels inference and
    // closes the listener. httplib then joins workers before core destruction.
#ifdef _WIN32
    if (GetConsoleCP())
        check(SetConsoleCtrlHandler(shutdownRequested, TRUE) != 0,
              "Cannot install console handler");
#else
    std::signal(SIGINT, shutdownRequested);
    std::signal(SIGTERM, shutdownRequested);
#endif
    std::atomic<bool> done{false};
    std::thread control([&] {
        while (!done.load()) {
            if (stopping.load()) {
                // A worker may still be validating its request when shutdown starts.
                gsv_cancel(engine.ptr.get());
                if (server.is_running()) {
                    cerr << "[gsv-server] Stopping" << endl;
                    server.stop();
                    while (!done.load()) {
                        gsv_cancel(engine.ptr.get());
                        this_thread::sleep_for(chrono::milliseconds(50));
                    }
                    break;
                }
            }
            this_thread::sleep_for(chrono::milliseconds(100));
        }
    });
    try {
        check(server.listen("127.0.0.1", port), "Server failed");
    } catch (...) {
        done = true;
        control.join();
        throw;
    }
    done = true;
    control.join();
#else
    check(server.listen("127.0.0.1", port), "Server failed");
#endif
    return 0;
}
