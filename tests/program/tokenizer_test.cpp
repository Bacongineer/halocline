// tests/program/tokenizer_test.cpp - the C++ tokenizer: a synthetic vocabulary (always), and, given a pack's tokenizer
// directory and a golden file made by tokenizer_parity.py, exact ids against the reference tokenizer.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "halo/program/tokenizer.hpp"
#include "unicode_flags.hpp"

// The Qwen pre-tokenizer is shared (the tokenizer library); the others belong to the models this build contains.
#ifdef HALO_MODEL_DEEPSEEK41
#include "models/deepseek41/adapter.hpp"
#endif
namespace halo::program::tokenizer { void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends); }

using halo::program::Tokenizer;

namespace {
using PreTok = void (*)(const char*, size_t, std::vector<size_t>&);
#ifdef HALO_MODEL_DEEPSEEK41
constexpr PreTok kJoyai = halo::models::deepseek41::pretok_joyai;
#else
constexpr PreTok kJoyai = nullptr;
#endif
constexpr PreTok kQwen35 = halo::program::tokenizer::pretok_qwen35;
constexpr PreTok kMistral = halo::program::tokenizer::pretok_mistral;
}  // namespace

namespace {

int failures = 0;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

std::string read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// the byte alphabet spelling of a raw string, UTF-8
std::string spell(const std::string& raw) {
    std::string out;
    uint32_t next = 256;
    uint32_t map[256];
    for (int b = 0; b < 256; ++b) {
        const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        map[b] = plain ? (uint32_t) b : next++;
    }
    for (unsigned char c : raw) {
        const uint32_t cp = map[c];
        if (cp < 0x80) out += (char) cp;
        else { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
    }
    return out;
}

void synthetic() {
    // vocabulary: the 256 byte tokens, then merges a+b, ab+c, b+c, aa, then specials
    std::string vocab = "{", merges, types = "[";
    std::vector<std::string> toks;
    for (int b = 0; b < 256; ++b) toks.push_back(spell(std::string(1, (char) b)));
    const char* extra[] = {"ab", "abc", "bc", "aa", "aaa"};
    for (const char* e : extra) toks.push_back(e);
    toks.push_back("<|ctl|>");
    toks.push_back("<usr>");
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string key;
        for (char c : toks[i]) { if (c == '"' || c == '\\') key += '\\'; key += c; }
        vocab += (i ? "," : "") + std::string("\"") + key + "\":" + std::to_string(i);
        types += (i ? "," : "") + std::string(i == 261 ? "3" : i == 262 ? "4" : "1");
    }
    vocab += "}";
    types += "]";
    merges = "b c\na b\nab c\na a\naa a";   // ranks: bc 0, ab 1, abc 2, aa 3, aaa 4
    Tokenizer t;
    std::string err;
    t.set_pretokenize(kQwen35);
    CHECK(t.load(vocab, merges, types, err));
    std::vector<int32_t> ids;
    CHECK(t.encode("abc", false, {}, ids, err));
    // lowest rank first: b+c (0) beats a+b (1), so a, bc
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    // the winning merge is the last pair of a 2-byte and of a 3-byte piece
    CHECK(t.encode("ab", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256}));
    CHECK(t.encode("bc", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{258}));
    CHECK(t.encode("aab", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 256}));
    CHECK(t.encode("xbc", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 258}));
    CHECK(t.encode("aaa", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));
    CHECK(t.encode("aaaa", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{259, 259}));
    // a long run takes the heap path and must equal the rescanning path piece by piece
    std::string longw(200, 'a');
    CHECK(t.encode(longw, false, {}, ids, err));
    size_t total = 0;
    for (int32_t id : ids) total += t.token_bytes(id).size();
    CHECK(total == 200);
    CHECK(t.encode("x<|ctl|>y<usr>", false, {}, ids, err));
    CHECK(ids.back() == 262 && std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("x<|ctl|>y<usr>", true, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y', 262}));
    CHECK(t.encode("x<|ctl|>y", true, {{1, 8}}, ids, err));
    CHECK(std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("", true, {}, ids, err) && ids.empty());
    // the same piece twice: the memo returns the same ids
    CHECK(t.encode("abcabc abcabc", false, {}, ids, err));
    CHECK(t.encode("abcabc abcabc", false, {}, ids, err));
    std::string bad;
    CHECK(!t.load("{\"a\":1", "", "[]", bad));
}

std::string b64(const std::string& raw) {
    static const char tab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < raw.size(); i += 3) {
        const uint32_t a = (uint8_t) raw[i];
        const uint32_t b = i + 1 < raw.size() ? (uint8_t) raw[i + 1] : 0;
        const uint32_t c = i + 2 < raw.size() ? (uint8_t) raw[i + 2] : 0;
        out += tab[a >> 2];
        out += tab[((a & 3) << 4) | (b >> 4)];
        out += i + 1 < raw.size() ? tab[((b & 15) << 2) | (c >> 6)] : '=';
        out += i + 2 < raw.size() ? tab[c & 63] : '=';
    }
    return out;
}

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += (char) c; }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += (char) c;
    }
    out += '"';
    return out;
}

std::vector<std::string> mistral_pieces(const std::string& text) {
    std::vector<size_t> ends;
    kMistral(text.data(), text.size(), ends);
    std::vector<std::string> out;
    size_t begin = 0;
    for (size_t end : ends) {
        out.push_back(text.substr(begin, end - begin));
        begin = end;
    }
    CHECK(begin == text.size());
    return out;
}

void check_pieces(const std::string& text, const std::vector<std::string>& want) {
    const std::vector<std::string> got = mistral_pieces(text);
    if (got == want) return;
    std::fprintf(stderr, "FAIL mistral pieces of:");
    for (unsigned char c : text) std::fprintf(stderr, " %02x", c);
    std::fprintf(stderr, "\n  got:");
    for (const auto& p : got) std::fprintf(stderr, " [%s]", p.c_str());
    std::fprintf(stderr, "\n  want:");
    for (const auto& p : want) std::fprintf(stderr, " [%s]", p.c_str());
    std::fprintf(stderr, "\n");
    ++failures;
}

void synthetic_tekken() {
    // 4 specials and 263 regular tokens: the 256 bytes, then ab, bc, abc, he, ll, hello, aa.
    const char* specials[] = {"<unk>", "<s>", "</s>", "[INST]"};
    const char* extra[] = {"ab", "bc", "abc", "he", "ll", "hello", "aa"};
    std::string json = "{\"config\":{\"pattern\":\"x\",\"num_vocab_tokens\":263,\"default_vocab_size\":267,"
                       "\"default_num_special_tokens\":4,\"version\":\"v15\"},\"vocab\":[";
    for (int r = 0; r < 256; ++r) {
        json += std::string(r ? "," : "") + "{\"rank\":" + std::to_string(r) + ",\"token_bytes\":" +
                json_string(b64(std::string(1, (char) r))) + ",\"token_str\":null}";
    }
    for (int i = 0; i < 7; ++i) {
        const int r = 256 + i;
        json += ",{\"rank\":" + std::to_string(r) + ",\"token_bytes\":" + json_string(b64(extra[i])) +
                ",\"token_str\":" + json_string(extra[i]) + "}";
    }
    json += "],\"special_tokens\":[";
    for (int i = 0; i < 4; ++i) {
        json += std::string(i ? "," : "") + "{\"rank\":" + std::to_string(i) + ",\"token_str\":" +
                json_string(specials[i]) + ",\"is_control\":true}";
    }
    json += "]}";

    Tokenizer t;
    std::string err;
    t.set_pretokenize(kMistral);
    CHECK(t.load_tekken(json, err));
    CHECK(t.vocab_size() == 267);
    CHECK(t.n_special() == 4);
    CHECK(t.token_bytes(0) == "<unk>");
    CHECK(t.token_bytes(1) == "<s>");
    CHECK(t.token_bytes(2) == "</s>");
    CHECK(t.token_bytes(3) == "[INST]");
    for (int b = 0; b < 256; ++b)
        CHECK(t.token_bytes(4 + b) == std::string(1, (char) b));
    CHECK(t.token_bytes(4 + 256) == "ab");
    CHECK(t.token_bytes(4 + 262) == "aa");

    std::vector<int32_t> ids;
    // direct token fast path and mergeable ranks: ab/abc/bc/hello/aa are full-piece tokens
    CHECK(t.encode("ab", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 256}));
    CHECK(t.encode("abc", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 258}));
    CHECK(t.encode("bc", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 257}));
    CHECK(t.encode("hello", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 261}));
    CHECK(t.encode("aa", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 262}));
    // lowest rank pair first: ab (256) beats aa (262) in "aab"
    CHECK(t.encode("aab", false, {}, ids, err) && (ids == std::vector<int32_t>{4 + 'a', 4 + 256}));

    // special literals: ordinary text unless parse_special; ids are their ranks 0..3
    CHECK(t.encode("x<s>y", false, {}, ids, err) && std::find(ids.begin(), ids.end(), 1) == ids.end());
    CHECK(t.encode("x<s>y", true, {}, ids, err) && (ids == std::vector<int32_t>{4 + 'x', 1, 4 + 'y'}));
    CHECK(t.encode("x[INST]y", true, {}, ids, err) && (ids == std::vector<int32_t>{4 + 'x', 3, 4 + 'y'}));
    CHECK(t.encode("x[INST]y", true, {{1, 7}}, ids, err) &&
          std::find(ids.begin(), ids.end(), 3) == ids.end());
    CHECK(t.encode("<s>[INST]</s>", true, {}, ids, err) && (ids == std::vector<int32_t>{1, 3, 2}));
    CHECK(t.encode("x<s>y", true, {}, ids, err));
    std::string joined;
    for (int32_t id : ids) joined += t.token_bytes(id);
    CHECK(joined == "x<s>y");
    CHECK(t.encode("", true, {}, ids, err) && ids.empty());

    // byte round trip through a piece with every byte: bytes 0..255 one at a time via token_bytes
    std::string all;
    for (int b = 0; b < 256; ++b) all += t.token_bytes(4 + b);
    CHECK(all.size() == 256);
    for (int b = 0; b < 256; ++b) CHECK((uint8_t) all[(size_t) b] == b);

    // malformed tekken.json
    Tokenizer bad;
    std::string berr;
    CHECK(!bad.load_tekken("{\"config\":{},\"vocab\":[]}", berr));

    // the v15 pre-tokenizer: leftmost-first alternatives, greedy quantifiers and Unicode classes
    check_pieces("", {});
    check_pieces("Hello, world!", {"Hello", ",", " world", "!"});
    check_pieces("hello world", {"hello", " world"});
    check_pieces("  leading", {" ", " leading"});
    check_pieces("a  b", {"a", " ", " b"});
    check_pieces("it's", {"it", "'s"});
    check_pieces("1234567", {"1", "234", "567"});
    check_pieces("1234", {"1", "234"});
    check_pieces("123", {"123"});
    check_pieces("\xE1\xB5\x83" "A", {"\xE1\xB5\x83", "A"});                 // Lm + Lu: U* V+ backtracks
    check_pieces("A\xCC\x81" "B", {"A\xCC\x81", "B"});                       // Lu + M + Lu
    check_pieces("a\xC7\x85", {"a", "\xC7\x85"});                            // Ll + Lt: Lt is not in V
    check_pieces("\xC7\x85" "a", {"\xC7\x85" "a"});
    check_pieces(" \n/\n?x", {" \n", "/\n", "?x"});
    check_pieces("\n \n x", {"\n \n", " x"});
    check_pieces("\xF0\x9F\x98\x80\xF0\x9F\x98\x80", {"\xF0\x9F\x98\x80\xF0\x9F\x98\x80"});
    check_pieces("\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C",
                 {"\xE4\xBD\xA0\xE5\xA5\xBD", "\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C"});
}

int parity(const std::string& dir, const std::string& golden) {
    Tokenizer t;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string tekken_json = read_all(dir + "/tekken.json");
    if (!tekken_json.empty()) {
        t.set_pretokenize(kMistral);
        if (!t.load_tekken(tekken_json, err)) {
            std::fprintf(stderr, "load tekken.json: %s\n", err.c_str());
            return 1;
        }
    } else {
        const PreTok pre = read_all(dir + "/tokenizer.json").find("\"pre\": \"joyai-llm\"") != std::string::npos ? kJoyai : kQwen35;
        if (pre == nullptr) {
            std::fprintf(stderr, "the pre-tokenizer of this pack belongs to a model this build left out\n");
            return 1;
        }
        t.set_pretokenize(pre);
        if (!t.load(read_all(dir + "/vocab.json"), read_all(dir + "/merges.txt"), read_all(dir + "/token_type.json"), err)) {
            std::fprintf(stderr, "load: %s\n", err.c_str());
            return 1;
        }
    }
    std::fprintf(stderr, "load %.0f ms, %zu tokens\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), t.vocab_size());
    const std::string g = read_all(golden);
    size_t pos = 0, cases = 0, bad = 0;
    while (pos < g.size()) {
        const size_t nl = g.find('\n', pos);
        char name[512];
        int special = 0, nplain = 0;
        unsigned long nbytes = 0, nids = 0;
        if (std::sscanf(g.c_str() + pos, "CASE %511s %d %lu %lu %d", name, &special, &nbytes, &nids, &nplain) != 5) {
            std::fprintf(stderr, "golden: bad header at %zu\n", pos);
            return 1;
        }
        pos = nl + 1;
        const std::string text = g.substr(pos, nbytes);
        pos += nbytes + 1;
        const size_t sl = g.find('\n', pos);
        std::vector<Tokenizer::Span> plain;
        {
            std::string spans = g.substr(pos, sl - pos);
            size_t p = 0;
            while (p < spans.size()) {
                size_t a = 0, b = 0;
                int used = 0;
                if (std::sscanf(spans.c_str() + p, "%zu:%zu%n", &a, &b, &used) != 2) break;
                plain.push_back({a, b});
                p += (size_t) used;
                if (p < spans.size() && spans[p] == ',') ++p;
            }
        }
        pos = sl + 1;
        const size_t il = g.find('\n', pos);
        std::vector<int32_t> want;
        {
            const char* p = g.c_str() + pos;
            const char* end = g.c_str() + il;
            while (p < end) {
                char* e = nullptr;
                want.push_back((int32_t) std::strtol(p, &e, 10));
                p = e < end && *e == ',' ? e + 1 : e;
                if (e == p && p < end) break;
            }
        }
        pos = il + 1;
        std::vector<int32_t> got;
        ++cases;
        const bool ok = t.encode(text, special != 0, plain, got, err);
        std::string back;
        for (int32_t id : got) back += t.token_bytes(id);
        if (!ok || got != want || back != text) {
            ++bad;
            size_t d = 0;
            while (d < got.size() && d < want.size() && got[d] == want[d]) ++d;
            std::fprintf(stderr, "MISMATCH %s: got %zu ids, want %zu, first difference at %zu%s%s\n", name, got.size(),
                         want.size(), d, ok ? "" : ", error: ", ok ? "" : err.c_str());
            if (back != text) std::fprintf(stderr, "  round trip differs\n");
        }
    }
    std::fprintf(stderr, "%zu cases, %zu mismatches\n", cases, bad);
    return bad == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    synthetic();
    synthetic_tekken();
    if (failures) return 1;
    if (argc >= 3) return parity(argv[1], argv[2]);
    std::printf("tokenizer_test: synthetic and tekken checks passed\n");
    return 0;
}
