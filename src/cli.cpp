#include "app.hpp"
// RFC 4180 quoting, embedded newlines, UTF-8 BOM and CRLF.
static vector<Args> csv(const string &data) {
    vector<Args> rows;
    Args row;
    string field;
    bool quoted = false, closed = false;
    size_t start = data.rfind("\xef\xbb\xbf", 0) == 0 ? 3 : 0;
    for (size_t i = start; i <= data.size(); i++) {
        char c = i == data.size() ? '\n' : data[i];
        if (quoted) {
            if (c != '"')
                field += c;
            else if (i + 1 < data.size() && data[i + 1] == '"') {
                field += c;
                i++;
            } else {
                quoted = false;
                closed = true;
            }
            continue;
        }
        if (c == ',' || c == '\r' || c == '\n') {
            row.push_back(field);
            field.clear();
            closed = false;
            if (c != ',') {
                if (row.size() != 1 || !row[0].empty())
                    rows.push_back(std::move(row));
                row.clear();
                if (c == '\r' && i + 1 < data.size() && data[i + 1] == '\n')
                    i++;
            }
        } else {
            check(!closed, "Unexpected text after closing quote");
            if (c == '"') {
                check(field.empty(), "Unexpected quote");
                quoted = true;
            } else
                field += c;
        }
    }
    check(!quoted && rows.size() >= 2, "Malformed or empty CSV");
    set<string> keys;
    for (auto &k : rows.front())
        check(!k.empty() && keys.insert(k).second, "Empty or duplicate header");
    return rows;
}
static void synth(Engine &e, Json o, fs::path base, bool overwrite) {
    auto resolve = [&](const Json &path) { return base / fs::u8path(path.get<string>()); };
    auto dest = resolve(o.at("output"));
    check(dest.extension() == ".wav", "Expected .wav output");
    check(overwrite || !fs::exists(dest), "Output exists: " + dest.u8string());
    Args clips = {loadFile(resolve(o.at("reference")))};
    if (o.contains("extra")) {
        check(o["extra"].is_array() && o["extra"].size() <= 16, "Expected up to 16 extra clips");
        size_t total = clips.front().size();
        for (auto &p : o["extra"]) {
            auto path = resolve(p);
            check(fs::file_size(path) <= 64 * 1024 * 1024 - total, "Reference clips exceed 64 MiB");
            clips.push_back(loadFile(path));
            total += clips.back().size();
            check(total <= 64 * 1024 * 1024, "Reference clips exceed 64 MiB");
        }
    }
    for (string k : {"reference", "extra", "output"})
        o.erase(k);
    Output result(e, o, clips);
    if (!dest.parent_path().empty())
        fs::create_directories(dest.parent_path());
    ofstream file(dest, ios::binary);
    file.write(static_cast<const char *>(result.data.wav.data), result.data.wav.size);
    file.close();
    check(bool(file), "Cannot write " + dest.u8string());
    cout << Json{{"file", dest.u8string()},
                 {"sampleRate", result.data.rate},
                 {"seed", result.data.seed},
                 {"reused", bool(result.data.reused)},
                 {"cacheHits", result.data.hits}}
                .dump()
         << endl;
}
static int execute(const Args &args) {
    Args directories;
    string dir = "models", batch;
    Json o = Json::object();
    bool overwrite = false;
    if (args.empty() || args[0] == "--help") {
        cout << "gsv-cli --models DIR [--model-dir NAME=PATH] --reference ref.wav --text TEXT "
                "--output out.wav [--extra "
                "ref2.wav] [--modelId NAME] [--steps 4] [--speed 1.1] [--overwrite]\n"
                "gsv-cli --models DIR [--model-dir NAME=PATH] --csv jobs.csv [--options "
                "settings.json]\nOptions: "
             << gsv_defaults() << endl;
        return 0;
    }
    for (size_t i = 0; i < args.size(); i++) {
        string k = args[i];
        if (k == "--overwrite") {
            overwrite = true;
            continue;
        }
        check(k.rfind("--", 0) == 0 && ++i < args.size(), "Missing argument: " + k);
        auto &v = args[i];
        if (k == "--model-dir")
            directories.push_back(args[i]);
        else if (k == "--models")
            dir = v;
        else if (k == "--csv")
            batch = v;
        else if (k == "--options")
            o.update(Json::parse(loadFile(fs::u8path(v))));
        else if (k == "--extra")
            o["extra"].push_back(v);
        else
            assignOption(o, k.substr(2), v);
    }
    Engine engine(dir);
    engine.addModels(directories);
    if (batch.empty()) {
        synth(engine, o, {}, overwrite);
        return 0;
    }
    auto path = fs::u8path(batch);
    auto rows = csv(loadFile(path));
    int errors = 0;
    for (size_t i = 1; i < rows.size(); i++)
        try {
            // A CSV record inherits CLI options, never the previous row's model.
            auto job = Json::parse(gsv_defaults());
            job.update(o);
            check(rows[i].size() == rows[0].size(), "Column count mismatch");
            for (size_t j = 0; j < rows[i].size(); j++)
                if (!rows[i][j].empty())
                    assignOption(job, rows[0][j], rows[i][j]);
            synth(engine, job, path.parent_path(), overwrite);
        } catch (const exception &ex) {
            cerr << "Record " << i << ": " << ex.what() << endl;
            errors++;
        }
    return errors ? 2 : 0;
}
