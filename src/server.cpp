#include "app.hpp"
#include <httplib.h>
#include <mutex>
static int execute(const Args &args) {
    string models = "models";
    int port = 9880;
    for (size_t i = 0; i < args.size(); i++) {
        auto k = args[i];
        if (k == "--help") {
            cout << "gsv-server [--models DIR] [--port 9880]\n";
            return 0;
        }
        check(++i < args.size(), "Missing argument");
        if (k == "--models")
            models = args[i];
        else if (k == "--port")
            port = stoi(args[i]);
        else
            throw runtime_error("Unknown option " + k);
    }
    check(port >= 1 && port <= 65535, "Invalid port");
    Engine engine(models);
    httplib::Server server;
    server.new_task_queue = []() { return new httplib::ThreadPool(3, 8); };
    server.set_payload_max_length(64 * 1024 * 1024);
    server.set_read_timeout(30, 0);
    mutex active;
    server.Get("/health", [](auto &, auto &res) {
        res.set_content(R"({"status":"ready","defaultBackend":"cpu"})", "application/json");
    });
    server.Get("/defaults",
               [](auto &, auto &res) { res.set_content(gsv_defaults(), "application/json"); });
    server.Post("/synthesize", [&](const httplib::Request &req, httplib::Response &res) {
        if (req.has_header("Origin") || req.get_header_value("X-GSV-Client") != "1") {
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
            res.set_header("Cache-Control", "no-store");
            res.set_content(static_cast<const char *>(result.data.wav.data), result.data.wav.size,
                            "audio/wav");
        } catch (const exception &ex) {
            res.status = 400;
            res.set_content(
                Json{{"error", ex.what()}}.dump(-1, ' ', false, Json::error_handler_t::replace),
                "application/json");
        }
    });
    cout << "Listening on http://127.0.0.1:" << port << endl;
    check(server.listen("127.0.0.1", port), "Server failed");
    return 0;
}
