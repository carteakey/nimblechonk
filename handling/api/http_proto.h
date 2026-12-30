// http_proto.h — POSIX HTTP/1.1 framing, Expect: 100-continue, chunked TE, auth,
// static MIME/path safety, OpenAI message parsing, and streaming StopFilter holdback.
#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "load/json.h"
#include "tokenizer/chat.h"

namespace nc {

// Streaming & non-streaming stop-sequence holdback filter:
// Holds back at most (max_stop_len - 1) trailing bytes so stop sequences NEVER leak over SSE or final content.
struct StopFilter {
    std::vector<std::string> stops;
    size_t max_len = 0;
    std::string pending;
    bool hit = false;

    explicit StopFilter(std::vector<std::string> s = {}) : stops(std::move(s)) {
        for (const auto& st : stops) max_len = std::max(max_len, st.size());
    }

    std::string push(std::string_view piece) {
        if (hit || piece.empty()) return {};
        if (stops.empty()) return std::string(piece);
        pending.append(piece.data(), piece.size());
        size_t best_pos = std::string::npos;
        for (const auto& st : stops) {
            if (st.empty()) continue;
            size_t pos = pending.find(st);
            if (pos != std::string::npos && pos < best_pos) best_pos = pos;
        }
        if (best_pos != std::string::npos) {
            hit = true;
            std::string emit = pending.substr(0, best_pos);
            pending.clear();
            return emit;
        }
        const size_t keep = max_len > 1 ? (max_len - 1) : 0;
        if (pending.size() <= keep) return {};
        const size_t n_emit = pending.size() - keep;
        std::string emit = pending.substr(0, n_emit);
        pending.erase(0, n_emit);
        return emit;
    }

    std::string flush() {
        if (hit) {
            pending.clear();
            return {};
        }
        std::string out = std::move(pending);
        pending.clear();
        return out;
    }
};

struct HttpReq {
    std::string method;
    std::string path;
    std::string body;
    std::map<std::string, std::string> headers;
};

enum class ReqReadStatus { OK, EOF_OR_IO, TOO_LARGE, BAD_REQUEST };

// Path & file helpers
std::string resolve_path(const std::string& root_dir, const std::string& p);
std::string find_data_file(const std::string& exe_d, const std::string& root_d, const std::string& name);
bool read_file_bytes(const std::string& path, std::string& out);
bool is_safe_rel_path(const std::string& p);
const char* mime_for_path(const std::string& p);

// Socket I/O & HTTP/1.1 protocol helpers
bool send_all(int fd, const char* data, size_t len);
bool send_str(int fd, const std::string& s);
bool is_client_disconnected(int fd);
void send_http_body(int fd, int status, const char* status_text,
                    const char* content_type, const std::string& body,
                    const char* extra_headers = "");
void send_http_json(int fd, int status, const char* status_text, const std::string& body);
ReqReadStatus read_http_req(int fd, HttpReq& req);
bool check_api_auth(const HttpReq& req, const std::string& api_key);

struct ToolChoice {
    enum Mode { AUTO = 0, NONE = 1, REQUIRED = 2, NAMED = 3 };
    Mode mode = AUTO;
    std::string function_name;
};

// OpenAI request parsing helpers
std::string normalize_effort(const std::string& raw, const std::string& fallback);
bool parse_messages_json(const Json& jmsgs, std::vector<ChatMessage>& out, std::string& err);
void merge_consecutive_user_messages(std::vector<ChatMessage>& msgs);
bool parse_tool_choice_json(const Json& req, const Json* jtools, ToolChoice& out, std::string& err);
bool parse_response_format_json(const Json& req, std::string& json_schema_out, std::string& err);

} // namespace nc
