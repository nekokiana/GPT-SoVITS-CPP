#include "internal.hpp"
#include <sstream>
namespace {
using Words = vector<string>;
Words chars(string s) {
    Words result;
    for (size_t i = 0; i < s.size();) {
        size_t j = i + 1;
        while (j < s.size() && (s[j] & 192) == 128)
            j++;
        result.push_back(s.substr(i, j - i));
        i = j;
    }
    return result;
}
int code(string c) {
    int v = uint8_t(c.at(0));
    if (c.size() == 1)
        return v;
    v &= (1 << (7 - c.size())) - 1;
    for (size_t i = 1; i < c.size(); i++)
        v = v * 64 + (c[i] & 63);
    return v;
}
bool mark(string s) { return s == "." || s == "," || s == "!" || s == "?" || s == "-" || s == "…"; }
I tokens(const Words &seq, const J &vocab) {
    I ids = {vocab.at("[CLS]").get<int>()};
    for (auto &c : seq)
        ids.push_back(vocab.value(c, vocab.at("[UNK]").get<int>()));
    ids.push_back(vocab.at("[SEP]"));
    return ids;
}
Words mandarin(gsv_engine &e, const Words &seq, const J &vocab) {
    auto &lex = e.dict("zh");
    auto &poly = lex.at("poly");
    auto &labels = lex.at("labels");
    // The shared exporter excludes these characters from G2PW. JS gets
    // their default readings from pinyin-pro. Keep dictionary overrides first.
    static const map<string, string> fallback = {
        {"一", "yi1"},  {"不", "bu4"},  {"和", "he2"},   {"咋", "za3"},   {"嗲", "dia3"},
        {"剖", "pou1"}, {"差", "cha4"}, {"攢", "zan3"},  {"倒", "dao3"},  {"難", "nan2"},
        {"奔", "ben1"}, {"勁", "jin4"}, {"拗", "ao4"},   {"肖", "xiao4"}, {"瘙", "sao4"},
        {"誒", "ei1"},  {"泊", "bo2"},  {"听", "ting1"}, {"噢", "o1"}};
    Words readings(seq.size()), traditional;
    map<pair<size_t, size_t>, vector<size_t>> requests;
    for (auto &c : seq)
        traditional.push_back(lex.at("traditional").value(c, c));
    for (size_t i = 0; i < seq.size(); i++) {
        if (mark(seq[i]))
            continue;
        auto c = traditional[i];
        if (!readings[i].empty())
            continue;
        string word;
        for (size_t j = i; j < min(seq.size(), i + 10); j++) {
            word += seq[j];
            if (lex.at("corrections").contains(word)) {
                auto &list = lex.at("corrections").at(word);
                if (list.size() == j - i + 1)
                    for (size_t k = i; k <= j; k++)
                        readings[k] = list.at(k - i);
            }
        }
        if (!readings[i].empty())
            continue;
        if (!poly.contains(c)) {
            readings[i] = lex.at("mono").value(c, "");
            if (readings[i].empty() && fallback.count(c))
                readings[i] = fallback.at(c);
            continue;
        }
        auto &choices = poly.at(c);
        int id = choices.at(1);
        if (e.optsJson.at("useG2pw").get<bool>()) {
            size_t left = i, right = i + 1;
            while (left && !mark(seq[left - 1]))
                left--;
            while (right < seq.size() && !mark(seq[right]))
                right++;
            if (right < seq.size())
                right++;
            requests[{left, right}].push_back(i);
        } else {
            readings[i] = labels.at(id);
        }
    }
    // Use the dynamic batch dimension of G2PW for characters in the same
    // punctuation-bounded context. Bound tokens per batch for long inputs.
    for (const auto &[range, positions] : requests) {
        const auto left = range.first;
        const auto ids =
            tokens(Words(traditional.begin() + left, traditional.begin() + range.second), vocab);
        const int64_t n = ids.size(), l = labels.size();
        const size_t limit = max<size_t>(1, min<size_t>(8, 512 / n));
        for (size_t start = 0; start < positions.size(); start += limit) {
            const int64_t count = min(limit, positions.size() - start);
            L rows(count * n), charIds(count), offsets(count);
            F allowed(count * l);
            for (int64_t row = 0; row < count; row++) {
                size_t i = positions.at(start + row);
                auto &choices = poly.at(traditional[i]);
                copy(ids.begin(), ids.end(), rows.begin() + row * n);
                charIds[row] = choices.at(0).get<int>();
                offsets[row] = i - left + 1;
                for (size_t k = 1; k < choices.size(); k++) {
                    int v = choices.at(k);
                    require(v >= 0 && v < l, "Invalid pronunciation label");
                    allowed[row * l + v] = 1;
                }
            }
            T input(std::move(rows), {count, n}), type(L(count * n), {count, n}),
                attention(L(count * n, 1), {count, n}), mask(std::move(allowed), {count, l}),
                ch(std::move(charIds), {count}), pos(std::move(offsets), {count});
            auto prob = e.run("g2pw", {{"input_ids", &input},
                                       {"token_type_ids", &type},
                                       {"attention_mask", &attention},
                                       {"phoneme_mask", &mask},
                                       {"char_ids", &ch},
                                       {"position_ids", &pos}})
                            .at("probs")
                            .f();
            require(prob.size() == size_t(count * l), "Bad G2PW batch shape");
            for (int64_t row = 0; row < count; row++) {
                size_t i = positions.at(start + row);
                auto &choices = poly.at(traditional[i]);
                int id = choices.at(1);
                for (size_t k = 2; k < choices.size(); k++) {
                    int v = choices.at(k);
                    if (prob.at(row * l + v) > prob.at(row * l + id))
                        id = v;
                }
                readings[i] = labels.at(id);
            }
        }
    }
    return readings;
}
// Read the longest dictionary match from the Open JTalk double-array trie.
string kana(gsv_engine &e, string text) {
    if (e.japanese.empty())
        e.japanese = e.unpack("ja");
    const auto &d = e.japanese;
    auto value = [&](size_t i) {
        require(i + 4 <= d.size(), "Bad Japanese dictionary");
        int32_t x;
        memcpy(&x, d.data() + i, 4);
        return int64_t(x);
    };
    int64_t table = 72 + value(24), features = table + value(28);
    string out;
    for (size_t i = 0; i < text.size();) {
        size_t end = i;
        int64_t b = value(72), offset = -1;
        for (size_t j = i; j < text.size(); j++) {
            int64_t k = 72 + (b + uint8_t(text[j]) + 1) * 8;
            if (k < 72 || k >= table || value(k + 4) != b)
                break;
            b = value(k);
            if (b < 0)
                break;
            int64_t t = 72 + b * 8;
            if (t >= table || value(t + 4) != b || value(t) >= 0)
                continue;
            int64_t entry = -value(t) - 1;
            if (entry & 255) {
                end = j + 1;
                offset = features + value(table + 16 * (entry >> 8) + 8);
            }
        }
        if (end == i) {
            size_t j = i + 1;
            while (j < text.size() && (text[j] & 192) == 128)
                j++;
            out += text.substr(i, j - i);
            i = j;
            continue;
        }
        auto stop = d.find(char(0), offset);
        require(stop != string::npos, "Invalid Japanese entry");
        istringstream fields(d.substr(offset, stop - offset));
        string s;
        for (int k = 0; k <= 8; k++)
            getline(fields, s, ',');
        out += s;
        i = end;
    }
    return out;
}
Words japanese(gsv_engine &e, string s) {
    static const Words rows =
        chars("アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモラリルレロガギ"
              "グゲゴザジズゼゾダヂヅデドバビブベボパピプペポ");
    static const Words heads = {"", "k", "s", "t", "n", "h", "m", "r", "g", "z", "d", "b", "p"};
    Words result;
    string last;
    for (string c : chars(kana(e, s))) {
        int cp = code(c);
        if (cp >= 0x3041 && cp <= 0x3096) {
            cp += 96;
            c = {char(0xe0 | (cp >> 12)), char(128 | ((cp >> 6) & 63)), char(128 | (cp & 63))};
        }
        if (c == "ー") {
            if (!last.empty())
                result.push_back(last);
            continue;
        }
        if (c == "ン" || c == "ッ") {
            result.push_back(c == "ン" ? "N" : "cl");
            continue;
        }
        auto it = find(rows.begin(), rows.end(), c);
        string head, v;
        if (it != rows.end()) {
            size_t n = it - rows.begin();
            head = heads[n / 5];
            v = string(1, "aiueo"[n % 5]);
            if (c == "シ")
                head = "sh";
            if (c == "チ")
                head = "ch";
            if (c == "ツ")
                head = "ts";
            if (c == "フ")
                head = "f";
            if (c == "ジ" || c == "ヂ")
                head = "j";
            if (c == "ヅ")
                head = "z";
        } else if (c == "ヤ" || c == "ユ" || c == "ヨ" || c == "ワ" || c == "ヲ") {
            head = c == "ワ" ? "w" : c == "ヲ" ? "" : "y";
            v = c == "ヤ" || c == "ワ" ? "a" : c == "ユ" ? "u" : "o";
        } else if (c == "ャ" || c == "ュ" || c == "ョ") {
            if (!result.empty() && result.back() == "i") {
                result.pop_back();
                if (!result.empty() && result.back() != "sh" && result.back() != "ch" &&
                    result.back() != "j")
                    result.back() += "y";
            }
            v = c == "ャ" ? "a" : c == "ュ" ? "u" : "o";
        } else if (c == "ァ" || c == "ィ" || c == "ゥ" || c == "ェ" || c == "ォ") {
            v = c == "ァ" ? "a" : c == "ィ" ? "i" : c == "ゥ" ? "u" : c == "ェ" ? "e" : "o";
        } else
            throw runtime_error("Unknown Japanese reading: " + c);
        if (!head.empty())
            result.push_back(head);
        result.push_back(v);
        last = v;
    }
    return result;
}
} // namespace
Features gsv_engine::process(string text, string lang) {
    auto &v = dict("vocabulary");
    auto &vocab = v.at("vocab");
    auto &symbols = v.at("symbols");
    map<string, int> ids;
    for (size_t i = 0; i < symbols.size(); i++)
        ids[symbols.at(i).get<string>()] = i;
    bool automatic = lang == "auto" || lang == "auto_yue";
    if (lang.find("all_") == 0)
        lang.erase(0, 4);
    if (automatic)
        lang = lang == "auto_yue" ? "yue" : "zh";
    static const map<string, string> punctuation = {
        {"。", "."}, {"，", ","}, {"！", "!"}, {"？", "?"}, {"、", ","},
        {"：", ","}, {"；", ","}, {":", ","},  {";", ","},  {"—", "-"}};
    auto raw = chars(text);
    if (automatic)
        for (auto &c : raw)
            if (code(c) >= 0x3040 && code(c) < 0x3100)
                lang = "ja";
    vector<pair<string, Words>> parts;
    static const Words digits = chars("零一二三四五六七八九");
    static const Words englishDigits = {"zero", "one", "two",   "three", "four",
                                        "five", "six", "seven", "eight", "nine"};
    for (string c : raw) {
        int original = code(c);
        if (original >= 0xff01 && original <= 0xff5e)
            c = string(1, char(original - 0xfee0));
        static const Words delimiters = chars("“”‘’「」『』（）【】《》〈〉[](){}");
        if (c == "\"" || find(delimiters.begin(), delimiters.end(), c) != delimiters.end())
            continue;
        if (punctuation.count(c))
            c = punctuation.at(c);
        int cp = code(c);
        if (cp == 10 || cp == 13 || cp == 9)
            c = " ";
        bool latin = cp < 128 && (isalpha(cp) || c == "'");
        string type = latin ? "en" : automatic && cp >= 0xac00 && cp <= 0xd7a3 ? "ko" : lang;
        if (mark(c) || c == " ")
            type = parts.empty() ? lang : parts.back().first;
        if (cp < 128 && isdigit(cp) && !parts.empty() && parts.back().first == "en")
            type = "en";
        if (cp < 128 && isdigit(cp)) {
            if (type == "en")
                c = " " + englishDigits[cp - 48] + " ";
            else
                c = type == "ko" ? chars("영일이삼사오육칠팔구")[cp - 48] : digits[cp - 48];
        }
        if (type == "zh" || type == "yue") {
            if (c == " ")
                continue;
            if (v.contains("simplified"))
                c = v.at("simplified").value(c, c);
        }
        if (parts.empty() || parts.back().first != type)
            parts.push_back({type, {}});
        parts.back().second.push_back(c);
    }
    require(!parts.empty(), "Empty text");
    if (!mark(parts.back().second.back()))
        parts.back().second.push_back(".");
    Features result;
    bool spoken = false;
    auto add = [&](string p) {
        if (!mark(p) && p != "空")
            spoken = true;
        result.phones.push_back(ids.count(p) ? ids.at(p) : ids.at("UNK"));
        require(result.phones.size() <= 4000, "Too many phones");
        result.bert.resize(result.phones.size() * 1024);
    };
    for (auto &[type, seq] : parts) {
        if (type == "zh") {
            require(seq.size() <= 510, "Chinese segment exceeds 510 characters");
            auto py = mandarin(*this, seq, vocab);
            if (optsJson["lowMemory"].get<bool>())
                sessions.erase("g2pw");
            auto token = tokens(seq, vocab);
            T hidden = ints(token);
            for (int k = 0; k < 4; k++) {
                auto name = "bert-" + to_string(k);
                hidden = run(name, {{"x", &hidden}}).at("hidden");
                if (optsJson["lowMemory"].get<bool>())
                    sessions.erase(name);
            }
            for (size_t i = 0; i < seq.size(); i++) {
                size_t start = result.bert.size();
                if (mark(seq[i]))
                    add(seq[i]);
                else {
                    auto s = py[i];
                    require(!s.empty(), "Unknown Mandarin character: " + seq[i]);
                    char tone = s.back();
                    if (tone >= '0' && tone <= '5')
                        s.pop_back();
                    else
                        tone = '5';
                    if (i + 1 < seq.size() && !py[i + 1].empty()) {
                        auto next = py[i + 1].back();
                        if (tone == '3' && next == '3')
                            tone = '2';
                        if (seq[i] == "不" && next == '4')
                            tone = '2';
                        if (seq[i] == "一" && !(i && seq[i - 1] == "第") && next >= '1' &&
                            next <= '4')
                            tone = next == '4' ? '2' : '4';
                    }
                    if (seq[i] == "的" || seq[i] == "了" || seq[i] == "吗")
                        tone = '5';
                    require(dict("zh").at("syllables").contains(s), "Unknown syllable " + s);
                    string pair = dict("zh").at("syllables").at(s);
                    auto pos = pair.find(' ');
                    add(pair.substr(0, pos));
                    add(pair.substr(pos + 1) + tone);
                }
                require(hidden.f().size() >= (i + 2) * 1024, "Bad BERT result");
                for (; start < result.bert.size(); start += 1024)
                    copy_n(hidden.f().begin() + (i + 1) * 1024, 1024, result.bert.begin() + start);
            }
        } else if (type == "en") {
            auto &lex = dict("en");
            auto &extra = dict("en-extra");
            string word;
            auto flush = [&]() {
                if (word.empty())
                    return;
                if (lex.contains(word))
                    for (auto &p : lex.at(word))
                        add(p);
                else if (extra.at("names").contains(word))
                    for (auto &p : extra.at("names").at(word))
                        add(p);
                else {
                    I input;
                    for (char c : word)
                        input.push_back(c == 39 ? 1 : c - 94);
                    input.push_back(2);
                    T letters = vec(input);
                    auto output = run("en-g2p", {{"letters", &letters}}).at("phones").i();
                    for (int p : output) {
                        if (p == 3)
                            break;
                        if (p >= 4)
                            add(extra.at("symbols").at(p));
                    }
                }
                word.clear();
            };
            for (auto &c : seq) {
                for (unsigned char a : c) {
                    if (isalpha(a) || a == 39)
                        word += char(tolower(a));
                    else
                        flush();
                }
                if (mark(c))
                    add(c);
            }
            flush();
        } else if (type == "yue") {
            auto &lex = dict("yue");
            for (size_t i = 0; i < seq.size();) {
                if (mark(seq[i])) {
                    add(seq[i++]);
                    continue;
                }
                string w, best;
                size_t end = i;
                for (size_t j = i; j < min(seq.size(), i + 16); j++) {
                    w += seq[j];
                    if (lex.contains(w)) {
                        best = w;
                        end = j + 1;
                    }
                }
                require(end > i, "Unknown Cantonese character: " + seq[i]);
                for (auto &p : lex.at(best))
                    add(p);
                i = end;
            }
        } else if (type == "ko") {
            static const Words onset = chars("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"),
                               vowels = {"ㅏ",   "ㅐ",   "ㅣㅏ", "ㅣㅐ", "ㅓ",   "ㅔ",   "ㅣㅓ",
                                         "ㅣㅔ", "ㅗ",   "ㅗㅏ", "ㅗㅐ", "ㅗㅣ", "ㅣㅗ", "ㅜ",
                                         "ㅜㅓ", "ㅜㅔ", "ㅜㅣ", "ㅣㅜ", "ㅡ",   "ㅡㅣ", "ㅣ"},
                               finals = {"",     "ㄱ",   "ㄲ",   "ㄱㅅ", "ㄴ",   "ㄴㅈ", "ㄴㅎ",
                                         "ㄷ",   "ㄹ",   "ㄹㄱ", "ㄹㅁ", "ㄹㅂ", "ㄹㅅ", "ㄹㅌ",
                                         "ㄹㅍ", "ㄹㅎ", "ㅁ",   "ㅂ",   "ㅂㅅ", "ㅅ",   "ㅆ",
                                         "ㅇ",   "ㅈ",   "ㅊ",   "ㅋ",   "ㅌ",   "ㅍ",   "ㅎ"};
            for (auto &c : seq) {
                int i = code(c) - 0xac00;
                if (i >= 0 && i < 11172) {
                    add(onset[i / 588]);
                    for (auto &p : chars(vowels[i / 28 % 21] + finals[i % 28]))
                        add(p);
                } else if (mark(c) || c == " ")
                    add(c == " " ? "空" : c);
                else
                    throw runtime_error("Expected Hangul");
            }
        } else {
            string block;
            for (auto &c : seq) {
                if (mark(c) || c == " ") {
                    if (!block.empty())
                        for (auto &p : ::japanese(*this, block))
                            add(p);
                    block.clear();
                    if (mark(c))
                        add(c);
                } else
                    block += c;
            }
        }
    }
    require(spoken, "No pronounceable text");
    return result;
}
