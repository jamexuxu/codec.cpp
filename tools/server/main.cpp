// tts-server — OpenAI-compatible speech endpoint over the TTS runner.
//
//   tts-server --model CODEC.gguf [--backbone LLAMA.gguf] [--host H] [--port P]
//
// One codec (+ backbone) pair is loaded at start-up and serves
//
//   POST /v1/audio/speech   {model, input, voice?, instructions?, response_format, speed?,
//                            + llama-server sampling fields: temperature, top_k, top_p, min_p,
//                              repeat_last_n, repeat_penalty, presence_penalty, frequency_penalty,
//                              dry_*, samplers, seed}
//   GET  /v1/audio/voices   the names `voice` accepts
//   GET  /v1/models
//   GET  /health
//
// Compressed formats and pitch-preserving speed adjustment are build options.
// `voice` accepts a model speaker name or custom voice name / ID.
// `instructions` is taken only by models with an instruct mode (CosyVoice).
// Sampling (a codec.cpp extension): llama-server's request fields override
// the server's --temp / --top-k / ... flags, which override the backbone GGUF's
// general.sampling.* (the model card's), which override llama.cpp's defaults.
// Audio is resampled to 24 kHz mono as OpenAI's formats specify.
//
// Responses stream: the input is synthesized a segment at a time
// (--segment-bytes) and, on models that support it, each segment is decoded
// in chunks of about --stream-chunk-ms while it generates.  The body is sent
// with chunked transfer encoding, or as `speech.audio.delta` /
// `speech.audio.done` events with `stream_format: "sse"`.  An error after the
// first chunk ends the stream early (an `error` event under SSE).
//
// --parallel N (llama-server's -np) serves N requests at once: the weights
// load once, each slot has its own codec and backbone contexts, and further
// requests wait for a free slot in arrival order.

#include "codec_common.h"
#include "tts_runner.h"
#include "audio_encode.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

namespace {

constexpr int32_t k_out_sample_rate = 24000;
constexpr size_t  k_max_input_chars = 4096;   // OpenAI's input limit

struct args {
    std::string model;
    std::string backbone;
    std::string speaker_file;
    std::string voice_dir;      // custom voices: stored here (*.gguf + *.json), served by id
    bool        allow_voice_create = false;   // POST /v1/audio/voices (needs voice_dir)
    bool        require_voice_consent = false;
    std::string model_id;       // `id` reported by /v1/models
    std::string default_voice;
    std::string host = "127.0.0.1";
    int32_t     port = 8080;
    std::string api_key;
    int32_t     n_threads  = 0;
    int32_t     n_parallel = 1;
    bool        use_gpu    = false;
    int32_t     max_frames = 0;
    int32_t     context_size = 0;
    int32_t     segment_bytes   = 160;    // ~10 s of speech per segment
    int32_t     stream_chunk_ms = 1000;
    std::vector<codec_model_kv_override> kv_overrides;
    // llama.cpp sampling defaults of every request (flags given: sampling_set).
    codec_common::tts_sampling sampling;
    std::string samplers;
    uint32_t    sampling_set = 0;
};

void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s --model CODEC.gguf [--backbone LLAMA.gguf] [--speaker-file SPK.gguf]\n"
        "          [--voice-dir DIR [--allow-voice-create] [--require-voice-consent]] [--default-voice NAME_OR_ID]\n"
        "          [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--model-id NAME]\n"
        "          [--gpu] [--n-threads N] [--parallel N (1)] [--max-frames N] [--context-size N] [--override-kv KEY=TYPE:VALUE]\n"
        "          [--segment-bytes N (160; 0 = whole input)] [--stream-chunk-ms N (1000; 0 = per segment)]\n"
        "          [llama.cpp sampling: --seed N --temp F --top-k N --top-p F --min-p F --repeat-last-n N\n"
        "           --repeat-penalty F --presence-penalty F --frequency-penalty F --dry-multiplier F\n"
        "           --dry-base F --dry-allowed-length N --dry-penalty-last-n N --samplers LIST]\n"
        "response formats in this build:", argv0);
    for (const auto & f : codec_util_audio_formats()) std::fprintf(stderr, " %s", f.c_str());
    std::fprintf(stderr, "\n");
}

const codec_common::tts_sampling_option * find_sampling_flag(const std::string & a) {
    for (const auto & o : codec_common::tts_sampling_options()) if (a == o.flag) return &o;
    return nullptr;
}

bool parse_args(int argc, char ** argv, args * out) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&]() -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); return nullptr; }
            return argv[++i];
        };
        const char * v = nullptr;
        if      (a == "--model")        { if (!(v = need())) return false; out->model = v; }
        else if (a == "--backbone")     { if (!(v = need())) return false; out->backbone = v; }
        else if (a == "--speaker-file") { if (!(v = need())) return false; out->speaker_file = v; }
        else if (a == "--model-id")     { if (!(v = need())) return false; out->model_id = v; }
        else if (a == "--default-voice") { if (!(v = need())) return false; out->default_voice = v; }
        else if (a == "--voice-dir")    { if (!(v = need())) return false; out->voice_dir = v; }
        else if (a == "--allow-voice-create") { out->allow_voice_create = true; }
        else if (a == "--require-voice-consent") { out->require_voice_consent = true; }
        else if (a == "--host")         { if (!(v = need())) return false; out->host = v; }
        else if (a == "--port")         { if (!(v = need())) return false; out->port = std::atoi(v); }
        else if (a == "--api-key")      { if (!(v = need())) return false; out->api_key = v; }
        else if (a == "--n-threads")    { if (!(v = need())) return false; out->n_threads = std::atoi(v); }
        else if (a == "--parallel" || a == "-np") { if (!(v = need())) return false; out->n_parallel = std::atoi(v); }
        else if (a == "--max-frames")   { if (!(v = need())) return false; out->max_frames = std::atoi(v); }
        else if (a == "--context-size") { if (!(v = need())) return false; out->context_size = std::atoi(v); if (out->context_size < 4096 || out->context_size > 32768) return false; }
        else if (a == "--segment-bytes")   { if (!(v = need())) return false; out->segment_bytes = std::atoi(v); }
        else if (a == "--stream-chunk-ms") { if (!(v = need())) return false; out->stream_chunk_ms = std::atoi(v); }
        else if (a == "--gpu")          { out->use_gpu = true; }
        else if (a == "--seed")         { if (!(v = need())) return false; out->sampling.seed = (uint32_t) std::strtoll(v, nullptr, 10); }
        else if (a == "--samplers")     { if (!(v = need())) return false; out->samplers = v;
                                          out->sampling_set |= codec_common::TTS_SAMPLING_SAMPLERS; }
        else if (const codec_common::tts_sampling_option * so = find_sampling_flag(a)) {
            if (!(v = need())) return false;
            if (so->f32) out->sampling.*(so->f32) = (float) std::atof(v);
            else         out->sampling.*(so->i32) = std::atoi(v);
            out->sampling_set |= so->bit;
        }
        else if (a == "--override-kv") {
            if (!(v = need())) return false;
            codec_model_kv_override ov;
            if (!codec_common::parse_kv_override(v, &ov)) {
                std::fprintf(stderr, "invalid --override-kv '%s' (want KEY=int|float|bool|str:VALUE)\n", v);
                return false;
            }
            out->kv_overrides.push_back(ov);
        }
        else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); return false; }
    }
    if (out->model_id.empty() && !out->model.empty()) {
        std::string base = out->model.substr(out->model.find_last_of("/\\") + 1);
        if (base.size() > 5 && base.compare(base.size() - 5, 5, ".gguf") == 0) base.resize(base.size() - 5);
        out->model_id = base;
    }
    if (out->allow_voice_create && out->voice_dir.empty()) {
        std::fprintf(stderr, "--allow-voice-create needs --voice-dir\n");
        return false;
    }
    return !out->model.empty();
}

// Custom voices (OpenAI custom voices: POST /v1/audio/voices, then
// "voice": {"id": ...}): codec speakers cloned from an uploaded sample, saved
// as <dir>/<id>.gguf (the voice) + <dir>/<id>.json (name, created_at) and
// loaded back at start.
struct custom_voice {
    std::string     id, name, consent;
    int64_t         created_at = 0;
    std::shared_ptr<codec_speaker> spk;
};

struct voice_store {
    std::map<std::string, custom_voice> voices;

    json describe(const custom_voice & v) const {
        return { { "object", "audio.voice" }, { "id", v.id }, { "name", v.name }, { "created_at", v.created_at }, { "type", "audio_sample" } };
    }
    void load(codec_audio_lm * alm, const std::string & dir) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
            if (e.path().extension() != ".json") continue;
            std::ifstream f(e.path());
            const json meta = json::parse(f, nullptr, /*allow_exceptions=*/false);
            if (!meta.is_object() || !meta.contains("id") || !meta["id"].is_string()) continue;
            custom_voice v;
            v.id = meta["id"].get<std::string>();
            v.name = meta.value("name", v.id);
            v.consent = meta.value("consent", std::string{});
            v.created_at = meta.value("created_at", (int64_t) 0);
            const std::string gguf = (std::filesystem::path(dir) / (v.id + ".gguf")).string();
            v.spk = std::shared_ptr<codec_speaker>(codec_audio_lm_load_voice(alm, gguf.c_str(), nullptr), codec_speaker_free);
            if (v.spk == nullptr) {
                std::fprintf(stderr, "voice %s skipped: %s\n", v.id.c_str(), codec_audio_lm_last_error(alm));
                continue;
            }
            voices[v.id] = v;
        }
    }
    std::shared_ptr<codec_speaker> find(const std::string & id) const {
        const auto it = voices.find(id);
        if (it != voices.end()) return it->second.spk;
        std::shared_ptr<codec_speaker> match;
        for (const auto & kv : voices) {
            if (kv.second.name != id) continue;
            if (match) return nullptr; // ambiguous legacy name: use the id
            match = kv.second.spk;
        }
        return match;
    }
};

std::string new_voice_id() {
    thread_local std::mt19937_64 rng(std::random_device{}() ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count());
    char buf[32];
    std::snprintf(buf, sizeof buf, "voice_%016llx", (unsigned long long) rng());
    return buf;
}

// Write metadata atomically so a restart never sees a partially written JSON file.
bool save_metadata(const std::filesystem::path & path, const json & value) {
    auto tmp = path;
    tmp += ".tmp";
    std::ofstream f(tmp, std::ios::binary);
    f << value.dump();
    f.close();
    std::error_code ec;
    if (f) std::filesystem::rename(tmp, path, ec);
    if (f && !ec) return true;
    std::filesystem::remove(tmp, ec);
    return false;
}

json error_json(const std::string & message, const char * type, const char * param) {
    json err = { { "message", message }, { "type", type }, { "param", nullptr }, { "code", nullptr } };
    if (param != nullptr) err["param"] = param;
    return err;
}

void send_error(httplib::Response & res, int status, const std::string & message,
                const char * type = "invalid_request_error", const char * param = nullptr) {
    res.status = status;
    res.set_content(json{ { "error", error_json(message, type, param) } }.dump(), "application/json");
}

std::string base64(const std::string & in) {
    static const char * tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t b0 = (unsigned char) in[i];
        const uint32_t b1 = i + 1 < in.size() ? (unsigned char) in[i + 1] : 0;
        const uint32_t b2 = i + 2 < in.size() ? (unsigned char) in[i + 2] : 0;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(i + 1 < in.size() ? tbl[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < in.size() ? tbl[v & 63] : '=');
    }
    return out;
}


// Encoded audio handed from a synthesis worker to the HTTP response.
class incremental_text {
public:
    bool append(const std::string & delta, bool final) {
        std::lock_guard<std::mutex> lock(m_);
        size_t count = 0;
        for (unsigned char c : delta) count += (c & 0xC0) != 0x80;
        if (ended_ || cancelled_ || count + chars_ > k_max_input_chars || delta.find('\0') != std::string::npos) return false;
        chars_ += count;
        pending_ += delta;
        ended_ = final;
        cv_.notify_all();
        return true;
    }

    int pull(std::string & fragment) {
        std::unique_lock<std::mutex> lock(m_);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
        for (;;) {
            if (cancelled_) return -1;
            size_t cut = 0;
            if (ended_) cut = pending_.size();
            else {
                // Preserve fragments across LLM token boundaries. Prefer
                // sentence/clause endings, then whitespace for long chunks.
                for (const auto & sep : {".", "!", "?", ",", ";", "\n", "。", "！", "？", "，", "；", "、"}) {
                    const size_t pos = pending_.rfind(sep);
                    if (pos != std::string::npos) cut = std::max(cut, pos + std::strlen(sep));
                }
                if (cut < 24 && pending_.size() < 160) cut = 0;
                if (cut == 0 && pending_.size() >= 160) {
                    const size_t space = pending_.find_last_of(" \t");
                    cut = space == std::string::npos ? 160 : space + 1;
                    while (cut < pending_.size() && ((unsigned char) pending_[cut] & 0xC0) == 0x80) ++cut;
                }
            }
            if (cut) {
                fragment = pending_.substr(0, cut);
                pending_.erase(0, cut);
                return 1;
            }
            if (ended_) return 0;
            if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) return -1;
        }
    }

    void cancel() {
        std::lock_guard<std::mutex> lock(m_);
        cancelled_ = true;
        cv_.notify_all();
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::string pending_;
    size_t chars_ = 0;
    bool ended_ = false, cancelled_ = false;
};

class speech_stream {
public:
    enum class item { bytes, done, failed };

    std::thread worker;
    std::shared_ptr<incremental_text> text;

    // Worker side.  put returns false once the client is gone.
    bool put(std::string bytes) {
        std::lock_guard<std::mutex> lock(m_);
        if (cancelled_) return false;
        if (!bytes.empty()) queue_.push_back(std::move(bytes));
        cv_.notify_all();
        return true;
    }
    void finish(bool ok, const std::string & err) {
        std::lock_guard<std::mutex> lock(m_);
        finished_ = true;
        ok_ = ok;
        error_ = err;
        cv_.notify_all();
    }

    // Response side.  wait_first: true once bytes are queued, or the run
    // ended well; false when it failed before producing any.
    bool wait_first() {
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait(lock, [&] { return !queue_.empty() || finished_; });
        return !queue_.empty() || ok_;
    }
    item take(std::string * bytes) {
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait(lock, [&] { return !queue_.empty() || finished_; });
        if (!queue_.empty()) {
            *bytes = std::move(queue_.front());
            queue_.pop_front();
            return item::bytes;
        }
        return ok_ ? item::done : item::failed;
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(m_);
        cancelled_ = true;
        queue_.clear();
        if (text) text->cancel();
    }
    bool cancelled() {
        std::lock_guard<std::mutex> lock(m_);
        return cancelled_;
    }
    std::string error() {
        std::lock_guard<std::mutex> lock(m_);
        return error_;
    }

private:
    std::mutex              m_;
    std::condition_variable cv_;
    std::deque<std::string> queue_;
    bool                    finished_  = false;
    bool                    ok_        = false;
    bool                    cancelled_ = false;
    std::string             error_;
};

struct voice_session {
    std::string voice;
    std::shared_ptr<codec_speaker> speaker;
    std::shared_ptr<codec_common::tts_runner_history> history = std::make_shared<codec_common::tts_runner_history>();
    std::shared_ptr<speech_stream> active;
    std::string active_turn;
    std::set<std::string> completed;
    bool cache_reused = false;
    std::chrono::steady_clock::time_point touched = std::chrono::steady_clock::now();
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
        std::printf("%s %s (%s)\n", argv[0], CODEC_VERSION, CODEC_BUILD_COMMIT);
        return 0;
    }
    args a;
    if (!parse_args(argc, argv, &a)) { print_usage(argv[0]); return 1; }
    // Runner progress lines show up as they happen in a log file.  The MSVC CRT
    // has no line buffering (_IOLBF is full buffering) and aborts on size 0.
#ifdef _WIN32
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#else
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    if (a.segment_bytes <= 0 && a.stream_chunk_ms > 0) {
        std::fprintf(stderr, "warning: --segment-bytes 0 with frame streaming re-decodes the whole growing clip "
                             "every chunk; long inputs get slow\n");
    }

    codec_common::tts_runner_params lp;
    lp.codec_path    = a.model;
    lp.backbone_path = a.backbone;
    lp.kv_overrides  = a.kv_overrides;
    lp.n_threads     = a.n_threads;
    lp.n_parallel    = a.n_parallel;
    lp.use_gpu       = a.use_gpu;
    lp.max_frames    = a.max_frames;
    lp.context_size  = a.context_size;
    lp.segment_bytes   = a.segment_bytes;
    lp.stream_chunk_ms = a.stream_chunk_ms;
    lp.sampling          = a.sampling;
    lp.samplers          = a.samplers;
    lp.sampling_user_set = a.sampling_set;

    std::string err;
    codec_common::tts_runner_session * session = codec_common::tts_runner_load(lp, &err);
    if (session == nullptr) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const codec_common::tts_runner_info info = codec_common::tts_runner_get_info(session, a.speaker_file);
    if (!info.error.empty()) {
        std::fprintf(stderr, "%s\n", info.error.c_str());
        codec_common::tts_runner_free(session);
        return 1;
    }
    std::mutex voices_mutex;   // `custom`; runs and voice work wait for a slot in the runner
    voice_store custom;
    std::map<std::string, json> consents;
    const auto consent_dir = std::filesystem::path(a.voice_dir) / "consents";
    if (!a.voice_dir.empty()) {
        codec_common::tts_runner_with_audio_lm(session, [&](codec_audio_lm * alm) { custom.load(alm, a.voice_dir); });
        std::error_code ec;
        std::filesystem::create_directories(consent_dir, ec);
        for (const auto & entry : std::filesystem::directory_iterator(consent_dir, ec)) {
            if (entry.path().extension() != ".json") continue;
            std::ifstream f(entry.path());
            const auto meta = json::parse(f, nullptr, false);
            const auto id = entry.path().stem().string();
            if (meta.is_object() && meta.value("id", std::string{}) == id &&
                std::filesystem::exists(consent_dir / (id + ".wav"))) consents[id] = meta;
        }
        std::fprintf(stderr, "tts-server: %zu custom voices in %s%s\n", custom.voices.size(), a.voice_dir.c_str(),
                     a.allow_voice_create ? " (creation enabled)" : "");
    }

    httplib::Server svr;
    // Incremental clients need a second HTTP connection to submit text while
    // receiving audio. Keep enough handlers for the bounded session registry.
    if (info.realtime_text) svr.new_task_queue = [] { return new httplib::ThreadPool(24); };
    std::mutex sessions_mutex;
    std::map<std::string, std::shared_ptr<voice_session>> sessions;
    auto prune_sessions = [&] {
        const auto cutoff = std::chrono::steady_clock::now() - std::chrono::minutes(15);
        for (auto it = sessions.begin(); it != sessions.end();) {
            if (!it->second->active && it->second->touched < cutoff) it = sessions.erase(it);
            else ++it;
        }
    };
    svr.set_pre_routing_handler([&](const httplib::Request & req, httplib::Response & res) {
        if (a.api_key.empty() || req.path == "/health") return httplib::Server::HandlerResponse::Unhandled;
        if (req.get_header_value("Authorization") != "Bearer " + a.api_key) {
            send_error(res, 401, "invalid API key", "authentication_error");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        const json m = { { "id", a.model_id }, { "object", "model" }, { "created", 0 }, { "owned_by", "codec.cpp" } };
        res.set_content(json{ { "object", "list" }, { "data", json::array({ m }) } }.dump(), "application/json");
    });

    svr.Get("/v1/audio/capabilities", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(json{{"sessions", info.realtime_text}, {"incremental_text", info.realtime_text},
                             {"context_size", info.context_size}}.dump(), "application/json");
    });
    svr.Post("/v1/audio/sessions", [&](const httplib::Request & req, httplib::Response & res) {
        if (!info.realtime_text) { send_error(res, 400, "model does not support voice sessions"); return; }
        const auto body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) { send_error(res, 400, "request body must be an object"); return; }
        auto conv = std::make_shared<voice_session>();
        std::string voice = a.default_voice;
        bool custom_only = false;
        if (body.contains("voice") && !body["voice"].is_null()) {
            const auto & v = body["voice"];
            if (v.is_string()) voice = v.get<std::string>();
            else if (v.is_object() && v.contains("id") && v["id"].is_string()) { voice = v["id"].get<std::string>(); custom_only = true; }
            else { send_error(res, 400, "invalid voice"); return; }
        }
        if (!voice.empty()) {
            std::lock_guard<std::mutex> lock(voices_mutex);
            conv->speaker = custom.find(voice);
            if (!conv->speaker && (custom_only || std::find(info.voices.begin(), info.voices.end(), voice) == info.voices.end())) {
                send_error(res, 400, "unknown voice"); return;
            }
        }
        conv->voice = conv->speaker ? "" : voice;
        const auto id = "tts_" + new_voice_id().substr(6);
        std::lock_guard<std::mutex> lock(sessions_mutex);
        prune_sessions();
        if (sessions.size() >= 8) { send_error(res, 429, "voice session limit reached"); return; }
        sessions.emplace(id, conv);
        res.set_content(json{{"id", id}, {"object", "audio.session"}, {"context_size", info.context_size}}.dump(), "application/json");
    });
    const std::string session_route = R"(/v1/audio/sessions/([^/]+))";
    svr.Get(session_route, [&](const httplib::Request & req, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(sessions_mutex);
        prune_sessions();
        const auto it = sessions.find(req.matches[1].str());
        if (it == sessions.end()) { send_error(res, 404, "voice session not found"); return; }
        const auto & conv = *it->second;
        res.set_content(json{{"id", it->first}, {"object", "audio.session"}, {"active", bool(conv.active)},
                             {"turns", conv.completed.size()}, {"cache_reused", conv.cache_reused},
                             {"context_rows", conv.active ? json(nullptr) : json(conv.history->n_rows)}}.dump(), "application/json");
    });
    svr.Post(session_route + "/text", [&](const httplib::Request & req, httplib::Response & res) {
        const auto body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("turn_id") || !body["turn_id"].is_string() ||
            (body.contains("delta") && !body["delta"].is_string()) || (body.contains("done") && !body["done"].is_boolean())) {
            send_error(res, 400, "turn_id, optional delta and done are required"); return;
        }
        std::lock_guard<std::mutex> lock(sessions_mutex);
        const auto it = sessions.find(req.matches[1].str());
        if (it == sessions.end()) { send_error(res, 404, "voice session not found"); return; }
        const auto & conv = *it->second;
        if (!conv.active || conv.active_turn != body["turn_id"].get<std::string>() || !conv.active->text) {
            send_error(res, 409, "no matching incremental turn"); return;
        }
        if (!conv.active->text->append(body.value("delta", std::string{}), body.value("done", false))) {
            send_error(res, 400, "text closed or input limit exceeded"); return;
        }
        res.set_content(R"({"ok":true})", "application/json");
    });
    svr.Post(session_route + "/cancel", [&](const httplib::Request & req, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(sessions_mutex);
        const auto it = sessions.find(req.matches[1].str());
        if (it == sessions.end()) { send_error(res, 404, "voice session not found"); return; }
        if (it->second->active) it->second->active->cancel();
        res.set_content(R"({"ok":true})", "application/json");
    });
    svr.Post(session_route + "/reset", [&](const httplib::Request & req, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(sessions_mutex);
        const auto it = sessions.find(req.matches[1].str());
        if (it == sessions.end()) { send_error(res, 404, "voice session not found"); return; }
        auto & conv = *it->second;
        if (conv.active) { send_error(res, 409, "voice session has an active turn"); return; }
        conv.history = std::make_shared<codec_common::tts_runner_history>();
        conv.completed.clear();
        conv.cache_reused = false;
        conv.touched = std::chrono::steady_clock::now();
        res.set_content(R"({"ok":true})", "application/json");
    });
    svr.Delete(session_route, [&](const httplib::Request & req, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(sessions_mutex);
        const auto it = sessions.find(req.matches[1].str());
        if (it == sessions.end()) { send_error(res, 404, "voice session not found"); return; }
        if (it->second->active) { send_error(res, 409, "voice session has an active turn"); return; }
        sessions.erase(it);
        res.set_content(R"({"deleted":true})", "application/json");
    });

    svr.Get("/v1/audio/voices", [&](const httplib::Request &, httplib::Response & res) {
        json j = { { "voices", info.voices } };
        const auto & default_voice = a.default_voice.empty() ? info.default_voice : a.default_voice;
        j["default"] = default_voice.empty() ? json(nullptr) : json(default_voice);
        json list = json::array();
        {
            std::lock_guard<std::mutex> lock(voices_mutex);
            for (const auto & kv : custom.voices) list.push_back(custom.describe(kv.second));
        }
        j["custom"] = list;
        j["object"] = "list";
        j["data"] = list;
        j["has_more"] = false;
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/v1/audio/voice_consents", [&](const httplib::Request & req, httplib::Response & res) {
        if (!a.allow_voice_create) { send_error(res, 403, "voice management disabled"); return; }
        if (!req.is_multipart_form_data() || !req.form.has_field("name") || !req.form.has_field("language") || !req.form.has_file("recording")) {
            send_error(res, 400, "multipart name, language and recording are required"); return;
        }
        const auto name = req.form.get_field("name"), language = req.form.get_field("language");
        const auto bytes = req.form.get_file("recording").content;
        if (name.empty() || name.size() > 256 || language.empty() || bytes.empty() || bytes.size() > 10 * 1024 * 1024) {
            send_error(res, 400, "invalid consent recording or metadata"); return;
        }
        const auto id = "cons_" + new_voice_id().substr(6);
        const auto path = consent_dir / (id + ".wav");
        std::ofstream file(path, std::ios::binary);
        file.write(bytes.data(), bytes.size());
        file.close();
        std::vector<float> pcm;
        int32_t n = 0, sr = 0;
        std::string err;
        std::error_code ec;
        if (!file || (!codec_common::load_ref_audio(path.string(), pcm, &n, &sr, &err) &&
                      !codec_util_decode_upload(path.string(), 120, &pcm, &err)) || pcm.empty()) {
            std::filesystem::remove(path, ec);
            send_error(res, 400, "recording must contain valid audio"); return;
        }
        json meta{{"id", id}, {"object", "audio.voice_consent"}, {"name", name}, {"language", language}, {"created_at", std::time(nullptr)}};
        std::lock_guard<std::mutex> lock(voices_mutex);
        if (!save_metadata(consent_dir / (id + ".json"), meta)) {
            std::filesystem::remove(path, ec);
            send_error(res, 500, "cannot save consent", "server_error"); return;
        }
        consents[id] = meta;
        res.set_content(meta.dump(), "application/json");
    });
    svr.Get("/v1/audio/voice_consents", [&](const httplib::Request & req, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(voices_mutex);
        int limit = 20;
        if (req.has_param("limit")) {
            const auto value = req.get_param_value("limit");
            char * end = nullptr;
            const long parsed = std::strtol(value.c_str(), &end, 10);
            if (end == value.c_str() || *end || parsed < 1 || parsed > 100) { send_error(res, 400, "invalid limit"); return; }
            limit = (int) parsed;
        }
        auto it = consents.begin();
        if (req.has_param("after")) {
            it = consents.find(req.get_param_value("after"));
            if (it == consents.end()) { send_error(res, 400, "unknown cursor"); return; }
            ++it;
        }
        json data = json::array();
        for (; it != consents.end() && (int) data.size() < limit; ++it) data.push_back(it->second);
        res.set_content(json{{"object", "list"}, {"data", data}, {"has_more", it != consents.end()},
            {"first_id", data.empty() ? json(nullptr) : data.front()["id"]},
            {"last_id", data.empty() ? json(nullptr) : data.back()["id"]}}.dump(), "application/json");
    });
    const std::string consent_route = R"(/v1/audio/voice_consents/([^/]+))";
    svr.Get(consent_route, [&](const httplib::Request & req, httplib::Response & res) {
        std::lock_guard<std::mutex> lock(voices_mutex);
        const auto it = consents.find(req.matches[1].str());
        if (it == consents.end()) { send_error(res, 404, "consent not found"); return; }
        res.set_content(it->second.dump(), "application/json");
    });
    svr.Post(consent_route, [&](const httplib::Request & req, httplib::Response & res) {
        if (!a.allow_voice_create) { send_error(res, 403, "voice management disabled"); return; }
        const auto body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("name") || !body["name"].is_string() || body["name"].get<std::string>().empty() || body["name"].get<std::string>().size() > 256) {
            send_error(res, 400, "a valid name is required"); return;
        }
        std::lock_guard<std::mutex> lock(voices_mutex);
        const auto it = consents.find(req.matches[1].str());
        if (it == consents.end()) { send_error(res, 404, "consent not found"); return; }
        auto meta = it->second;
        meta["name"] = body["name"];
        if (!save_metadata(consent_dir / (it->first + ".json"), meta)) { send_error(res, 500, "cannot save consent", "server_error"); return; }
        it->second = meta;
        res.set_content(meta.dump(), "application/json");
    });
    svr.Delete(consent_route, [&](const httplib::Request & req, httplib::Response & res) {
        if (!a.allow_voice_create) { send_error(res, 403, "voice management disabled"); return; }
        std::lock_guard<std::mutex> lock(voices_mutex);
        const auto id = req.matches[1].str();
        const auto it = consents.find(id);
        if (it == consents.end()) { send_error(res, 404, "consent not found"); return; }
        std::error_code ec;
        std::filesystem::remove(consent_dir / (id + ".json"), ec);
        if (ec) { send_error(res, 500, "cannot delete consent", "server_error"); return; }
        consents.erase(it);
        std::filesystem::remove(consent_dir / (id + ".wav"), ec);
        res.set_content(json{{"id", id}, {"object", "audio.voice_consent"}, {"deleted", true}}.dump(), "application/json");
    });

    // Create a voice from a recording (at most 30 s). A supplied consent ID
    // must refer to a local recording; installations may require it.
    // ref_text is an optional transcript for models that use it.
    svr.Post("/v1/audio/voices", [&](const httplib::Request & req, httplib::Response & res) {
        if (a.voice_dir.empty() || !a.allow_voice_create) {
            send_error(res, 403, "voice creation is disabled (start the server with --voice-dir DIR --allow-voice-create)");
            return;
        }
        if (!req.is_multipart_form_data() || !req.form.has_field("name") || !req.form.has_file("audio_sample")) {
            send_error(res, 400, "multipart 'name' and 'audio_sample' are required");
            return;
        }
        const std::string name = req.form.get_field("name");
        if (name.empty() || name.size() > 256) { send_error(res, 400, "invalid voice name"); return; }
        if (req.form.has_field("type") && req.form.get_field("type") != "audio_sample") {
            send_error(res, 400, "this model supports audio_sample voice creation only"); return;
        }
        const std::string ref_text = req.form.has_field("ref_text") ? req.form.get_field("ref_text") : "";
        const std::string consent = req.form.has_field("consent") ? req.form.get_field("consent") : "";
        {
            std::lock_guard<std::mutex> lock(voices_mutex);
            if ((a.require_voice_consent || !consent.empty()) && !consents.count(consent)) {
                send_error(res, 400, "valid consent recording ID required", "invalid_request_error", "consent"); return;
            }
        }
        const std::string id = new_voice_id();
        const std::filesystem::path dir(a.voice_dir);
        const std::string upload = (dir / ("." + id + ".wav")).string();
        const std::string & bytes = req.form.get_file("audio_sample").content;
        if (bytes.empty() || bytes.size() > 10 * 1024 * 1024) { send_error(res, 400, "invalid audio_sample size"); return; }
        {
            std::ofstream f(upload, std::ios::binary);
            f.write(bytes.data(), (std::streamsize) bytes.size());
        }
        std::vector<float> pcm;
        int32_t n = 0, sr = 0;
        std::string err;
        bool read = codec_common::load_ref_audio(upload, pcm, &n, &sr, &err);
        if (!read && codec_util_decode_upload(upload, 30, &pcm, &err)) {
            read = true;
            sr = 24000;
            n = (int32_t) pcm.size();
        }
        std::error_code ec;
        std::filesystem::remove(upload, ec);
        if (!read || n <= 0 || sr <= 0) { send_error(res, 400, "invalid audio_sample or duration exceeds limit", "invalid_request_error", "audio_sample"); return; }
        if (n > (int64_t) 30 * sr) { send_error(res, 400, "audio_sample is longer than 30 seconds", "invalid_request_error", "audio_sample"); return; }

        custom_voice v;
        v.id = id;
        v.name = name;
        v.consent = consent;
        v.created_at = (int64_t) std::time(nullptr);
        int status = 0;
        std::string fail;
        codec_common::tts_runner_with_audio_lm(session, [&](codec_audio_lm * alm) {
            v.spk = std::shared_ptr<codec_speaker>(codec_audio_lm_create_voice(alm, pcm.data(), n, sr, ref_text.empty() ? nullptr : ref_text.c_str()), codec_speaker_free);
            if (v.spk == nullptr) { status = 400; fail = codec_audio_lm_last_error(alm); return; }
            if (!codec_audio_lm_save_voice(alm, v.spk.get(), (dir / (id + ".gguf")).string().c_str(), id.c_str())) {
                v.spk.reset();
                status = 500;
                fail = codec_audio_lm_last_error(alm);
            }
        });
        if (status == 400) { send_error(res, 400, fail, "invalid_request_error", "audio_sample"); return; }
        if (status != 0) { send_error(res, 500, fail, "server_error"); return; }
        std::lock_guard<std::mutex> lock(voices_mutex);
        if (custom.find(name) || std::find(info.voices.begin(), info.voices.end(), name) != info.voices.end()) {
            std::filesystem::remove(dir / (id + ".gguf"), ec);
            send_error(res, 409, "voice name already exists"); return;
        }
        auto meta = custom.describe(v);
        if (!consent.empty()) meta["consent"] = consent;
        if ((!consent.empty() && !consents.count(consent)) || !save_metadata(dir / (id + ".json"), meta)) {
            std::filesystem::remove(dir / (id + ".gguf"), ec);
            std::filesystem::remove(dir / (id + ".json"), ec);
            send_error(res, 500, "cannot save voice metadata", "server_error"); return;
        }
        custom.voices[id] = v;
        std::fprintf(stderr, "voice %s (%s): %.1fs reference\n", id.c_str(), name.c_str(), (double) n / sr);
        res.set_content(custom.describe(v).dump(), "application/json");
    });

    svr.Delete(R"(/v1/audio/voices/([^/]+))", [&](const httplib::Request & req, httplib::Response & res) {
        if (!a.allow_voice_create) { send_error(res, 403, "voice management disabled"); return; }
        std::lock_guard<std::mutex> lock(voices_mutex);
        const std::string id = req.matches[1];
        const auto it = custom.voices.find(id);
        if (it == custom.voices.end()) { send_error(res, 404, "voice not found"); return; }
        if (a.default_voice == id || a.default_voice == it->second.name) {
            send_error(res, 409, "cannot delete configured default voice"); return;
        }
        std::error_code ec;
        const std::filesystem::path dir(a.voice_dir);
        std::filesystem::remove(dir / (id + ".json"), ec);
        if (ec) { send_error(res, 500, "cannot remove voice metadata", "server_error"); return; }
        custom.voices.erase(it);
        std::filesystem::remove(dir / (id + ".gguf"), ec);
        res.set_content(json{{"id", id}, {"object", "audio.voice.deleted"}, {"deleted", true}}.dump(), "application/json");
    });

    auto speech_handler = [&](const httplib::Request & req, httplib::Response & res) {
        json body = json::parse(req.body, nullptr, /*allow_exceptions=*/false);
        if (!body.is_object()) { send_error(res, 400, "request body is not a JSON object"); return; }
        std::shared_ptr<voice_session> conv;
        std::string session_id, turn_id, user_text;
        bool incremental = false;
        if (req.matches.size() > 1) {
            session_id = req.matches[1].str();
            std::lock_guard<std::mutex> lock(sessions_mutex);
            prune_sessions();
            const auto it = sessions.find(session_id);
            if (it == sessions.end()) { send_error(res, 404, "voice session not found"); return; }
            conv = it->second;
            if (conv->active) { send_error(res, 409, "voice session has an active turn"); return; }
            if (body.contains("voice")) { send_error(res, 400, "voice is bound to the session"); return; }
            if ((body.contains("incremental") && !body["incremental"].is_boolean()) ||
                (body.contains("turn_id") && !body["turn_id"].is_string()) ||
                (body.contains("user_text") && !body["user_text"].is_string())) {
                send_error(res, 400, "invalid incremental, turn_id or user_text"); return;
            }
            incremental = body.value("incremental", false);
            turn_id = body.value("turn_id", std::string{});
            user_text = body.value("user_text", std::string{});
            if ((incremental && turn_id.empty()) || turn_id.size() > 128 || user_text.size() > 4 * k_max_input_chars || user_text.find('\0') != std::string::npos) {
                send_error(res, 400, "invalid turn_id or user_text"); return;
            }
            if (turn_id.empty()) turn_id = new_voice_id();
        } else if (body.contains("incremental") || body.contains("user_text")) {
            send_error(res, 400, "realtime input requires a voice session"); return;
        }
        auto str_field = [&](const char * key, std::string * out) -> bool {
            if (!body.contains(key) || body[key].is_null()) return true;
            if (!body[key].is_string()) { send_error(res, 400, std::string("'") + key + "' must be a string", "invalid_request_error", key); return false; }
            *out = body[key].get<std::string>();
            return true;
        };
        std::string model, input, voice, instructions, format, stream_format;
        std::shared_ptr<codec_speaker> custom_spk;
        if (conv) custom_spk = conv->speaker;
        if (body.contains("voice") && body["voice"].is_object()) {
            // A custom voice: {"id": "voice_..."}.
            const json & vid = body["voice"]["id"];
            {
                std::lock_guard<std::mutex> lock(voices_mutex);
                custom_spk = vid.is_string() ? custom.find(vid.get<std::string>()) : nullptr;
            }
            if (custom_spk == nullptr) {
                send_error(res, 400, "unknown custom voice id", "invalid_request_error", "voice");
                return;
            }
            body.erase("voice");
        }
        if (!str_field("model", &model) || !str_field("input", &input) || !str_field("voice", &voice) ||
            !str_field("instructions", &instructions) || !str_field("response_format", &format) ||
            !str_field("stream_format", &stream_format)) {
            return;
        }
        if (input.empty() && !incremental) { send_error(res, 400, "'input' is required", "invalid_request_error", "input"); return; }
        size_t n_chars = 0;   // UTF-8 code points
        for (unsigned char c : input) n_chars += (c & 0xC0) != 0x80;
        if (n_chars > k_max_input_chars) {
            send_error(res, 400, "'input' exceeds 4096 characters", "invalid_request_error", "input");
            return;
        }
        if (format.empty()) {
            const auto formats = codec_util_audio_formats();
            if (std::find(formats.begin(), formats.end(), "mp3") == formats.end()) {
                send_error(res, 400, "response_format is required in builds without MP3", "invalid_request_error", "response_format");
                return;
            }
            format = "mp3";
        }
        if (!stream_format.empty() && stream_format != "audio" && stream_format != "sse") {
            send_error(res, 400, "stream_format '" + stream_format + "' is not supported",
                       "invalid_request_error", "stream_format");
            return;
        }
        double speed = 1.0;
        if (body.contains("speed") && !body["speed"].is_null()) {
            if (!body["speed"].is_number() || !std::isfinite(body["speed"].get<double>()) ||
                body["speed"].get<double>() < 0.25 || body["speed"].get<double>() > 4.0) {
                send_error(res, 400, "'speed' must be between 0.25 and 4.0", "invalid_request_error", "speed");
                return;
            }
            speed = body["speed"].get<double>();
        }
        std::string tempo_err;
        auto tempo = codec_util_tempo::create(k_out_sample_rate, speed, &tempo_err);
        if (!tempo) { send_error(res, 400, tempo_err, "invalid_request_error", "speed"); return; }
        // llama-server's sampling fields (numbers; samplers a ';' string or an array).
        codec_common::tts_runner_params rs = lp;
        for (const auto & o : codec_common::tts_sampling_options()) {
            if (!body.contains(o.json) || body[o.json].is_null()) continue;
            if (!body[o.json].is_number()) {
                send_error(res, 400, std::string("'") + o.json + "' must be a number", "invalid_request_error", o.json);
                return;
            }
            if (o.f32) rs.sampling.*(o.f32) = body[o.json].get<float>();
            else       rs.sampling.*(o.i32) = body[o.json].get<int32_t>();
            rs.sampling_user_set |= o.bit;
        }
        if (body.contains("seed") && body["seed"].is_number()) {
            const int64_t s = body["seed"].get<int64_t>();
            rs.sampling.seed = s < 0 ? CODEC_AUDIO_LM_DEFAULT_SEED : (uint32_t) s;
        }
        if (body.contains("samplers") && !body["samplers"].is_null()) {
            std::string list;
            if (body["samplers"].is_string()) list = body["samplers"].get<std::string>();
            else if (body["samplers"].is_array()) {
                for (const auto & n : body["samplers"]) if (n.is_string()) list += (list.empty() ? "" : ";") + n.get<std::string>();
            }
            rs.samplers = list;
            rs.sampling_user_set |= codec_common::TTS_SAMPLING_SAMPLERS;
        }
        if (!instructions.empty() && !info.takes_instruct) {
            send_error(res, 400, "this model takes no 'instructions'", "invalid_request_error", "instructions");
            return;
        }
        if (conv) voice = conv->voice;
        else if (voice.empty() && !custom_spk) voice = a.default_voice;
        if (!voice.empty() && custom_spk == nullptr) {
            std::lock_guard<std::mutex> lock(voices_mutex);
            custom_spk = custom.find(voice);   // a custom voice's id given as a string
            if (custom_spk != nullptr) voice.clear();
        }
        if (!voice.empty()) {
            bool known = false;
            for (const auto & v : info.voices) known = known || v == voice;
            if (!known) {
                std::string list;
                for (const auto & v : info.voices) list += (list.empty() ? "" : ", ") + v;
                send_error(res, 400, "unknown voice '" + voice + "' (available: " + (list.empty() ? "none" : list) + ")",
                           "invalid_request_error", "voice");
                return;
            }
        }
        // Reject a format this build lacks before spending the synthesis on it.
        {
            std::string ferr;
            if (!codec_util_audio_format_ok(format, &ferr)) {
                send_error(res, 400, ferr, "invalid_request_error", "response_format");
                return;
            }
        }

        std::string enc_err;
        std::unique_ptr<codec_util_audio_encoder> enc =
            codec_util_audio_encoder::create(format, k_out_sample_rate, /*total_samples=*/-1, &enc_err);
        if (!enc) { send_error(res, 500, enc_err, "server_error"); return; }
        const std::string content_type = enc->content_type();

        codec_common::tts_runner_params rp = rs;
        rp.text         = input;
        rp.voice        = voice;
        rp.speaker_file = custom_spk ? "" : a.speaker_file;
        rp.voice_spk    = custom_spk.get();
        rp.instruct     = instructions;
        const bool sse  = stream_format == "sse";

        // Synthesis runs on a worker that queues the encoded bytes.  The
        // handler waits for the first bytes (or the failure) before choosing
        // the response, so a run that fails before any audio still gets an
        // error status, not a truncated 200.
        auto st = std::make_shared<speech_stream>();
        if (incremental) {
            st->text = std::make_shared<incremental_text>();
            if (!st->text->append(input, false)) { send_error(res, 400, "invalid initial input"); return; }
            rp.text.clear();
            rp.next_text = [text = st->text](std::string & fragment) { return text->pull(fragment); };
        }
        if (conv) {
            std::lock_guard<std::mutex> lock(sessions_mutex);
            const auto it = sessions.find(session_id);
            if (it == sessions.end() || it->second != conv || conv->active || conv->completed.count(turn_id)) {
                send_error(res, 409, "voice session or turn no longer available"); return;
            }
            rp.history = conv->history;
            rp.user_text = user_text;
            // A continuous turn must not split into independent prompts.
            rp.stream_chunk_ms = a.stream_chunk_ms > 0 ? a.stream_chunk_ms : 500;
            conv->active = st;
            conv->active_turn = turn_id;
            res.set_header("X-TTS-Turn-Id", turn_id);
        }
        st->worker = std::thread([&, st, rp, custom_spk, conv, turn_id, enc = std::move(enc), tempo = std::move(tempo), format, n_chars, sse]() mutable {
            const int32_t prior_rows = rp.history ? rp.history->n_rows : 0;
            const size_t prior_size = rp.history ? rp.history->rows.size() : 0;
            std::unique_ptr<codec_util_resampler> rs;
            size_t n_out = 0;
            std::string err;
            auto encode = [&](const std::vector<float> & pcm) {
                if (pcm.empty()) return true;
                n_out += pcm.size();
                std::string bytes;
                if (!enc->push(pcm.data(), pcm.size(), &bytes, &err)) return false;
                return st->put(std::move(bytes));
            };
            auto adjust = [&](const std::vector<float> & pcm) {
                std::vector<float> out;
                return tempo->push(pcm, &out, &err) && encode(out);
            };
            rp.on_audio = [&](const float * pcm, int32_t n, int32_t sr, int32_t nch) {
                if (!rs) rs = std::make_unique<codec_util_resampler>(sr, k_out_sample_rate);
                const std::vector<float> mono = codec_common::downmix_mono(pcm, (size_t) n, nch);
                std::vector<float> out;
                rs->push(mono.data(), mono.size(), &out);
                return adjust(out);
            };
            codec_common::tts_runner_result r;
            bool ok = codec_common::tts_runner_run(session, rp, &r);
            if (!ok) err = r.error;
            if (ok && rs) {
                std::vector<float> out;
                rs->finish(&out);
                ok = adjust(out);
            }
            if (ok) {
                std::vector<float> out;
                ok = tempo->finish(&out, &err) && encode(out);
            }
            std::string tail;
            ok = ok && enc->finish(&tail, &err) && st->put(std::move(tail));
            if (conv) {
                std::lock_guard<std::mutex> lock(sessions_mutex);
                ok = ok && !st->cancelled();
                if (ok) {
                    conv->completed.insert(turn_id);
                    conv->cache_reused = r.cache_reused;
                    std::fprintf(stderr, "voice session turn: %d context rows, KV cache %s\n", r.context_rows, r.cache_reused ? "reused" : "prefilled");
                } else if (rp.history->n_rows != prior_rows) {
                    // Encoding or cancellation failed after the runner committed.
                    // Replace the history to invalidate any cached partial turn.
                    auto previous = std::make_shared<codec_common::tts_runner_history>();
                    previous->rows.assign(rp.history->rows.begin(), rp.history->rows.begin() + prior_size);
                    previous->n_rows = prior_rows;
                    conv->history = std::move(previous);
                }
                if (st->text) st->text->cancel();
                conv->active.reset();
                conv->active_turn.clear();
                conv->touched = std::chrono::steady_clock::now();
            }
            if (ok) {
                std::fprintf(stderr, "speech: %zu chars -> %.2fs %s%s (%d frames, stop=%s, %.0f ms)\n",
                             n_chars, (double) n_out / k_out_sample_rate, format.c_str(), sse ? " sse" : "",
                             r.n_frames, r.stop_reason.c_str(), r.total_ms);
            } else {
                std::fprintf(stderr, "speech failed: %s\n", st->cancelled() ? "client disconnected" : err.c_str());
            }
            st->finish(ok, err);
        });

        if (!incremental && !st->wait_first()) {
            st->worker.join();
            send_error(res, 500, st->error(), "server_error");
            return;
        }
        res.set_chunked_content_provider(sse ? "text/event-stream" : content_type,
            [st, sse](size_t, httplib::DataSink & sink) {
                std::string bytes;
                for (;;) {
                    const speech_stream::item it = st->take(&bytes);
                    if (it == speech_stream::item::bytes) {
                        const std::string data = sse
                            ? "data: " + json{ { "type", "speech.audio.delta" }, { "audio", base64(bytes) } }.dump() + "\n\n"
                            : bytes;
                        if (!sink.write(data.data(), data.size())) { st->cancel(); return false; }
                        continue;
                    }
                    if (it == speech_stream::item::done) {
                        if (sse) {
                            const std::string ev = "data: " + json{ { "type", "speech.audio.done" } }.dump() + "\n\n";
                            sink.write(ev.data(), ev.size());
                        }
                        sink.done();
                        return true;
                    }
                    // Failed after audio started: an error event under SSE, else a cut-off body.
                    if (!sse) return false;
                    const std::string ev = "data: " + json{ { "type", "error" },
                                                           { "error", error_json(st->error(), "server_error", nullptr) } }.dump() + "\n\n";
                    sink.write(ev.data(), ev.size());
                    sink.done();
                    return true;
                }
            },
            [st](bool) {
                st->cancel();
                if (st->worker.joinable()) st->worker.join();
            });
    };
    svr.Post("/v1/audio/speech", speech_handler);
    svr.Post(session_route + "/speech", speech_handler);

    std::fprintf(stderr, "tts-server: %s on http://%s:%d (%zu voices, %d parallel)\n",
                 a.model_id.c_str(), a.host.c_str(), a.port, info.voices.size(), std::max(1, a.n_parallel));
    const bool listened = svr.listen(a.host, a.port);
    codec_common::tts_runner_free(session);
    if (!listened) {
        std::fprintf(stderr, "failed to listen on %s:%d\n", a.host.c_str(), a.port);
        return 1;
    }
    return 0;
}
