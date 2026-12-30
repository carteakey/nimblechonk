// t_radix_kv.cpp — Unit tests for Wave B:
//   1. GPU attn_compact_window (FP32 & FP8, non-overlapping & overlapping sink+tail)
//   2. YAML config parsing & dumping for kv_window, kv_sink, vram_reserve_soft_mb, dense_fp8, mtp_spec
//   3. Multi-branch Radix Trie structural tests via public snapshot/eviction/edge invariants
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "api/http_proto.h"
#include "api/http_server.h"
#include "config/yaml_config.h"
#include "kernels/gpu/attn.h"
#include "kernels/gpu/cuda.h"
#include "radix/radix_cache.h"
#include "telemetry/reporter.h"
#include "tokenizer/chat.h"
#include "tokenizer/tekken.h"
#include "update/updater.h"
#include "vision/img_decode.h"

using namespace nc;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* name) {
    if (ok) {
        g_pass++;
        printf("[PASS] %s\n", name);
    } else {
        g_fail++;
        printf("[FAIL] %s\n", name);
    }
}

static void test_attn_compact(bool fp8, int len, int sink, int tail, const char* label) {
    gpu::AttDims d{};
    d.dim = 64;
    d.heads = 4;
    d.head_dim = 128;
    d.idx_heads = 2;
    d.idx_dim = 64;
    d.idx_topk = 64;
    d.idx_eps = 1e-5f;

    std::vector<f32> ones_d(d.dim, 1.0f), zeros_d(d.dim, 0.0f);
    std::vector<f32> ones_k(d.idx_dim, 1.0f), zeros_k(d.idx_dim, 0.0f);

    gpu::AttOpts ao{};
    ao.fp8 = fp8;
    ao.grow = false;

    gpu::AttCore* att = gpu::attn_create(d, ones_d, zeros_d, ones_k, zeros_k, 512, ao);
    gpu::AttCacheLayout lay = gpu::attn_cache_layout(att);

    // Fill each array with a unique deterministic byte pattern per (array, row, byte_offset)
    std::vector<std::vector<u8>> src(lay.n_arrays);
    std::vector<const void*> src_ptrs(lay.n_arrays);
    for (int a = 0; a < lay.n_arrays; ++a) {
        src[a].resize((size_t)len * lay.stride[a]);
        for (int r = 0; r < len; ++r) {
            u8* row = src[a].data() + (size_t)r * lay.stride[a];
            for (size_t j = 0; j < lay.stride[a]; ++j) {
                row[j] = (u8)(((r * 37 + a * 101 + (int)j * 13) ^ 0x5A) & 0xFF);
            }
        }
        src_ptrs[a] = src[a].data();
    }

    gpu::attn_import(att, 0, len, src_ptrs.data());
    check(gpu::attn_len(att) == len, (std::string(label) + ": import len").c_str());

    gpu::attn_compact_window(att, sink, tail);
    gpu::sync();
    const int want_len = sink + tail;
    check(gpu::attn_len(att) == want_len, (std::string(label) + ": compacted len").c_str());

    std::vector<std::vector<u8>> dst(lay.n_arrays);
    std::vector<void*> dst_ptrs(lay.n_arrays);
    for (int a = 0; a < lay.n_arrays; ++a) {
        dst[a].resize((size_t)want_len * lay.stride[a], 0);
        dst_ptrs[a] = dst[a].data();
    }
    gpu::attn_export(att, 0, want_len, dst_ptrs.data());

    bool exact = true;
    const int src_tail0 = len - tail;
    for (int a = 0; a < lay.n_arrays && exact; ++a) {
        const size_t st = lay.stride[a];
        // Check sink rows [0..sink)
        if (sink > 0 && memcmp(dst[a].data(), src[a].data(), (size_t)sink * st) != 0) exact = false;
        // Check tail rows [sink..sink+tail) == orig [len-tail..len)
        if (tail > 0 && memcmp(dst[a].data() + (size_t)sink * st,
                               src[a].data() + (size_t)src_tail0 * st,
                               (size_t)tail * st) != 0) exact = false;
    }
    check(exact, (std::string(label) + ": byte-exact sink+tail preservation").c_str());
    gpu::attn_destroy(att);
}

static void test_yaml_config() {
    const std::string yaml = R"(
memory:
  vram_reserve_hard_mb: 300.0
  vram_reserve_soft_mb: 352.0
  kv_window: 8192
  kv_sink: 64
core:
  dense_fp8: true
  mtp_spec: true
)";
    NimbleConfig cfg;
    std::string err;
    bool ok = parse_yaml_config(yaml, cfg, &err);
    check(ok, "yaml_config: parse Wave B fields");
    check(cfg.memory.vram_reserve_hard_mb == 300.0 && cfg.memory.vram_reserve_soft_mb == 352.0,
          "yaml_config: hard/soft VRAM floors");
    check(cfg.memory.kv_window == 8192 && cfg.memory.kv_sink == 64,
          "yaml_config: kv_window & kv_sink");
    check(cfg.core.dense_fp8 && cfg.core.mtp_spec,
          "yaml_config: dense_fp8 & mtp_spec");

    std::string dumped = dump_yaml_config(cfg, "test");
    NimbleConfig round;
    bool ok2 = parse_yaml_config(dumped, round, &err);
    check(ok2 && round.memory.kv_window == 8192 && round.memory.kv_sink == 64 &&
          round.core.dense_fp8 && round.core.mtp_spec &&
          round.memory.vram_reserve_soft_mb == 352.0,
          "yaml_config: round-trip dump->parse");
}

static void test_handling_and_radix_helpers() {
    // 1. StopFilter holdback across streaming chunks (never leaks partial stop prefix)
    {
        StopFilter sf({"</END>", "STOP"});
        std::string out;
        out += sf.push("Hello ");
        out += sf.push("world</E");
        check(!sf.hit && out == "Hello wor", "StopFilter: holds back partial stop suffix");
        out += sf.push("ND>trailing");
        check(sf.hit && out == "Hello world", "StopFilter: truncates cleanly at stop without leak");
        out += sf.flush();
        check(out == "Hello world", "StopFilter: flush after hit returns empty");
    }
    {
        StopFilter sf({"</END>"});
        std::string out;
        out += sf.push("Clean </E");
        out += sf.push("xit text");
        out += sf.flush();
        check(!sf.hit && out == "Clean </Exit text", "StopFilter: flushes non-matching prefix cleanly");
    }

    // 2. Semantic JSON equivalence in same_tool_calls (reordered keys, whitespace, "" == "{}")
    {
        std::vector<ToolCall> a = {{"read", "{\"path\": \"/a/b.txt\", \"limit\": 100}"}};
        std::vector<ToolCall> b = {{"read", "{\"limit\":100,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> c = {{"read", "{\"limit\":200,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> d = {{"web",  "{\"limit\":100,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> e1 = {{"ping", ""}};
        std::vector<ToolCall> e2 = {{"ping", "{ }"}};
        check(same_tool_calls(a, b), "same_tool_calls: key-order & whitespace invariant");
        check(!same_tool_calls(a, c), "same_tool_calls: detects value mismatch");
        check(!same_tool_calls(a, d), "same_tool_calls: detects tool name rewrite");
        check(same_tool_calls(e1, e2), "same_tool_calls: treats empty args == '{}'");
    }

    // 3. Base64 & data-URL parser
    {
        std::string mime, err;
        std::vector<u8> bytes;
        bool ok = vision::parse_data_url("data:image/png;base64,SGVsbG8=", mime, bytes, &err);
        check(ok && mime == "image/png" && bytes.size() == 5 && memcmp(bytes.data(), "Hello", 5) == 0,
              "vision::parse_data_url: decodes valid base64 data URI");
        check(!vision::parse_data_url("https://example.com/a.png", mime, bytes, &err),
              "vision::parse_data_url: rejects non-data URLs cleanly");
    }

    // 4. Telemetry installation ID, overwrite reset, spool persistence, and semver comparison
    {
        std::string tmp_id = "/tmp/nc_test_iid_" + std::to_string(getpid());
        std::string tmp_spool = "/tmp/nc_test_spool_" + std::to_string(getpid()) + ".json";
        remove(tmp_id.c_str());
        remove(tmp_spool.c_str());

        std::string id1 = load_or_create_installation_id(tmp_id);
        std::string id1_again = load_or_create_installation_id(tmp_id);
        check(valid_installation_id(id1) && id1 == id1_again,
              "telemetry: 48-hex installation_id created and persisted");

        std::string id2 = reset_installation_id(tmp_id);
        std::string id2_read = load_or_create_installation_id(tmp_id);
        check(valid_installation_id(id2) && id2 != id1 && id2 == id2_read,
              "telemetry: reset_installation_id strictly overwrites without appending");

        NimbleConfig tcfg;
        tcfg.telemetry.id_path = tmp_id;
        tcfg.telemetry.spool_path = tmp_spool;
        tcfg.telemetry.offline = true;
        tcfg.telemetry.extended = false;
        TelemetryHardwareInfo hw;
        hw.gpu_name = "RTX 5070 Ti";
        hw.model_name = "mistral-5-nano-heretic-mxfp4";
        {
            StatsReporter rep;
            rep.init(tcfg, "", hw);
            rep.record_generation(1234, 185.5, 3450.0);
            rep.record_error("parse_error");
            std::string basic_json = rep.build_payload_json(utc_day_string());
            check(basic_json.find("\"tokens\":1234") != std::string::npos &&
                  basic_json.find("\"extended\"") == std::string::npos,
                  "telemetry: basic payload contains tokens and omits extended");
            check(rep.flush_pending(true) == 0, "telemetry: --offline suppresses network flush");
        }
        {
            tcfg.telemetry.extended = true;
            StatsReporter rep2;
            rep2.init(tcfg, "", hw);
            std::string ext_json = rep2.build_payload_json(utc_day_string());
            check(ext_json.find("\"tokens\":1234") != std::string::npos &&
                  ext_json.find("\"extended\"") != std::string::npos &&
                  ext_json.find("\"parse_error\":1") != std::string::npos,
                  "telemetry: spool reloads across restarts and includes extended when opted in");
        }
        remove(tmp_id.c_str());
        remove(tmp_spool.c_str());

        check(compare_semver("1.2.3", "1.2.4") < 0 &&
              compare_semver("v1.2.3", "1.2.3") == 0 &&
              compare_semver("1.3.0", "v1.2.9") > 0,
              "updater: compare_semver handles v-prefix and major/minor/patch");
    }

    // 5. v1.2.5 stability regression tests: malformed messages, tool_call JSON, StopFilter 1-char splits
    {
        std::vector<ChatMessage> out;
        std::string err;
        Json bad_empty = Json::parse("[]", 2);
        check(!parse_messages_json(bad_empty, out, err) && !err.empty(),
              "http_proto: rejects empty messages array cleanly");

        err.clear();
        const char* bad_img_raw = "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{}}]}]";
        Json bad_img = Json::parse(bad_img_raw, strlen(bad_img_raw));
        check(!parse_messages_json(bad_img, out, err) && !err.empty(),
              "http_proto: rejects missing image_url cleanly");

        StopFilter sf({"<|STOP|>"});
        std::string acc;
        const std::string input = "abc<|STOP|>xyz";
        for (char c : input) {
            std::string piece(1, c);
            acc += sf.push(piece);
            if (sf.hit) break;
        }
        check(sf.hit && acc == "abc", "StopFilter: handles 1-byte streaming stop boundary");
        check(sf.flush().empty(), "StopFilter: empty flush after 1-byte hit");
    }
}

static std::string b64_encode_byte(u8 b) {
    static const char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out(4, '=');
    out[0] = kTab[(b >> 2) & 0x3F];
    out[1] = kTab[(b & 0x03) << 4];
    return out;
}

static Tekken make_test_tekken() {
    std::string js = "{\"config\":{\"pattern\":\"";
    const std::string& pat = presplit_pattern(Presplit::DIGIT_SINGLE);
    for (char c : pat) {
        if (c == '\\' || c == '"') js.push_back('\\');
        js.push_back(c);
    }
    js += "\",\"default_vocab_size\":296,\"default_num_special_tokens\":40,\"version\":\"v15\"},\"special_tokens\":[";
    struct Sp { int rank; const char* name; };
    const Sp sps[] = {
        {0, "<unk>"}, {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"},
        {5, "[AVAILABLE_TOOLS]"}, {6, "[/AVAILABLE_TOOLS]"}, {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"},
        {9, "[TOOL_CALLS]"}, {10, "[IMG]"}, {12, "[IMG_BREAK]"}, {13, "[IMG_END]"},
        {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"}, {32, "[ARGS]"},
        {34, "[THINK]"}, {35, "[/THINK]"}, {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"},
    };
    for (size_t i = 0; i < sizeof(sps) / sizeof(sps[0]); ++i) {
        if (i) js += ',';
        js += "{\"rank\":" + std::to_string(sps[i].rank) + ",\"token_str\":\"" + sps[i].name + "\",\"is_control\":true}";
    }
    js += "],\"vocab\":[";
    for (int r = 0; r < 256; ++r) {
        if (r) js += ',';
        js += "{\"rank\":" + std::to_string(r) + ",\"token_bytes\":\"" + b64_encode_byte((u8)r) + "\"}";
    }
    js += "]}";
    TekkenOptions opt;
    opt.quiet = true;
    return Tekken::parse(js.data(), js.size(), opt, "<test>");
}

static void test_pi_compat_and_tool_images() {
    // 1. Consecutive assistant messages (Issue #4 / Pi compaction)
    {
        std::vector<ChatMessage> msgs;
        msgs.push_back({"system", "sys"});
        msgs.push_back({"user", "hi"});
        ChatMessage a1{"assistant", "part one", "thought one"};
        ChatMessage a2{"assistant", "part two", "thought two"};
        msgs.push_back(a1);
        msgs.push_back(a2);
        msgs.push_back({"user", "next"});
        normalize_system_messages(msgs);
        merge_consecutive_user_messages(msgs);
        merge_consecutive_assistant_messages(msgs);
        check(msgs.size() == 4 && msgs[2].role == "assistant" &&
              msgs[2].content == "part one\n\npart two" &&
              msgs[2].reasoning == "thought one\n\nthought two" &&
              chat_error(msgs, "low").empty(),
              "pi_compat: merges consecutive assistant messages into valid alternation");
    }
    // Consecutive assistant: plain text followed by tool_call assistant message
    {
        std::vector<ChatMessage> msgs;
        msgs.push_back({"user", "run it"});
        msgs.push_back({"assistant", "Let me check."});
        ChatMessage a_tc{"assistant", "", "", {{"read", "{\"path\":\"a.txt\"}"}}};
        msgs.push_back(a_tc);
        msgs.push_back({"tool", "ok"});
        msgs.push_back({"assistant", "Done."});
        msgs.push_back({"user", "thanks"});
        normalize_system_messages(msgs);
        merge_consecutive_user_messages(msgs);
        merge_consecutive_assistant_messages(msgs);
        check(msgs.size() == 5 && msgs[1].role == "assistant" &&
              msgs[1].content == "Let me check." && msgs[1].tool_calls.size() == 1 &&
              chat_error(msgs, "high").empty(),
              "pi_compat: merges plain assistant into following tool_calls assistant");
    }

    // 2. Multiple leading + mid-chat system/developer messages (Pi compaction)
    {
        const char* raw = R"([
            {"role":"system","content":"sys A"},
            {"role":"developer","content":"sys B"},
            {"role":"user","content":"turn 1"},
            {"role":"assistant","content":"reply 1"},
            {"role":"system","content":"<compaction>summary</compaction>"},
            {"role":"user","content":"turn 2"}
        ])";
        std::vector<ChatMessage> msgs;
        std::string err;
        Json j = Json::parse(raw, strlen(raw));
        check(parse_messages_json(j, msgs, err), "pi_compat: parses leading + mid-chat system/developer messages");
        normalize_system_messages(msgs);
        merge_consecutive_user_messages(msgs);
        merge_consecutive_assistant_messages(msgs);
        check(msgs.size() == 4 &&
              msgs[0].role == "system" && msgs[0].content == "sys A\n\nsys B" &&
              msgs[3].role == "user" && msgs[3].content == "<compaction>summary</compaction>\n\nturn 2" &&
              chat_error(msgs, "high").empty(),
              "pi_compat: normalizes leading & mid-chat system messages without HTTP 400");
    }

    // 3. normalize_effort + effort == "none" pre-closed [THINK][/THINK]
    {
        check(normalize_effort("xhigh", "low") == "max", "effort: xhigh -> max");
        check(normalize_effort("XHIGH", "low") == "max", "effort: case-insensitive XHIGH -> max");
        check(normalize_effort("off", "high") == "none", "effort: off -> none");
        check(normalize_effort("none", "high") == "none", "effort: none -> none");
        check(normalize_effort("minimal", "high") == "low", "effort: minimal -> low");
        check(normalize_effort("medium", "low") == "high", "effort: medium -> high");
        check(normalize_effort("unknown", "high") == "high", "effort: unknown -> fallback");
        check(model_settings_json("none") == "{\"reasoning_effort\": \"low\"}",
              "effort: model_settings_json('none') emits reasoning_effort low");

        Tekken tok = make_test_tekken();
        std::vector<ChatMessage> msgs = {{"user", "hi"}};
        std::vector<int> ids = build_prompt(tok, msgs, "none");
        const int id_think = tok.special("[THINK]");
        const int id_end_think = tok.special("[/THINK]");
        check(ids.size() >= 2 && ids[ids.size() - 2] == id_think && ids[ids.size() - 1] == id_end_think,
              "effort: build_prompt with effort='none' appends [THINK][/THINK]");
    }

    // 4. Tool-result image parts rendered as [IMG] blocks without shifting img_cursor
    {
        // Minimal valid 1x1 PNG (67 bytes) base64
        const char* kPng1x1 = "data:image/png;base64,"
                              "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        std::string raw = std::string(R"([
            {"role":"user","content":"screenshot please"},
            {"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"snap","arguments":"{}"}}]},
            {"role":"tool","content":[
                {"type":"text","text":"captured:"},
                {"type":"image_url","image_url":{"url":")") + kPng1x1 + R"("}}
            ]},
            {"role":"assistant","content":"Got it."},
            {"role":"user","content":[
                {"type":"text","text":"compare with this:"},
                {"type":"image_url","image_url":{"url":")" + kPng1x1 + R"("}}
            ]}
        ])";
        std::vector<ChatMessage> msgs;
        std::string err;
        Json j = Json::parse(raw.data(), raw.size());
        check(parse_messages_json(j, msgs, err), "tool_images: parse_messages_json accepts image_url in tool role");
        check(chat_has_images(msgs) && msgs[2].role == "tool" && msgs[2].parts.size() == 2 &&
              msgs[2].parts[1].kind == ContentPart::IMAGE,
              "tool_images: tool message preserves IMAGE ContentPart");

        Tekken tok = make_test_tekken();
        const int id_img = tok.special("[IMG]");
        const int id_brk = tok.special("[IMG_BREAK]");
        const int id_end = tok.special("[IMG_END]");
        const int id_tr0 = tok.special("[TOOL_RESULTS]");
        const int id_tr1 = tok.special("[/TOOL_RESULTS]");
        // Tool image layout: 1x2 (2 patches); User image layout: 2x1 (2 patches)
        std::vector<ImageLayout> layouts = {{1, 2}, {2, 1}};
        std::vector<PromptEmbedRef> refs;
        std::vector<int> ids = build_prompt_mm(tok, msgs, "low", id_img, id_brk, id_end, layouts, refs);

        // Verify refs: 2 patches for ordinal 0 (tool) + 2 patches for ordinal 1 (user)
        bool refs_ok = (refs.size() == 4 &&
                        refs[0].image_ordinal == 0 && refs[0].patch_index == 0 &&
                        refs[1].image_ordinal == 0 && refs[1].patch_index == 1 &&
                        refs[2].image_ordinal == 1 && refs[2].patch_index == 0 &&
                        refs[3].image_ordinal == 1 && refs[3].patch_index == 1);
        // Verify ordinal 0 [IMG] tokens lie strictly inside [TOOL_RESULTS] ... [/TOOL_RESULTS]
        size_t tr_open = 0, tr_close = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == id_tr0) tr_open = i;
            if (ids[i] == id_tr1) tr_close = i;
        }
        bool inside_tool = (tr_open > 0 && tr_close > tr_open &&
                            refs[0].token_index > tr_open && refs[1].token_index < tr_close &&
                            refs[2].token_index > tr_close);
        check(refs_ok && inside_tool,
              "tool_images: renders [IMG] inside [TOOL_RESULTS] and preserves img_cursor for later user image");

        std::vector<PromptEmbedRef> refs_c;
        PromptCounts pc;
        std::vector<int> ids_c = build_prompt_counted(tok, msgs, "low", id_img, id_brk, id_end, layouts, refs_c, pc);
        check(ids_c == ids && pc.messages.size() == 5 &&
              pc.messages[2].role == "tool" && pc.messages[2].image_tokens == 3 &&
              pc.messages[4].role == "user" && pc.messages[4].image_tokens == 4,
              "tool_images: build_prompt_counted matches build_prompt_mm and counts tool image tokens");
    }
}

int main() {
    gpu::init();
    // Non-overlapping compaction (sink=16, tail=64, len=300 -> src_tail0=236 > 80)
    test_attn_compact(false, 300, 16, 64, "FP32 non-overlap");
    test_attn_compact(true,  300, 16, 64, "FP8 non-overlap");
    // Overlapping compaction (sink=32, tail=200, len=250 -> dst [32..232) overlaps src [50..250)!)
    test_attn_compact(false, 250, 32, 200, "FP32 overlap");
    test_attn_compact(true,  250, 32, 200, "FP8 overlap");
    // Zero sink edge case
    test_attn_compact(true,  200, 0, 128, "FP8 zero-sink");
    test_yaml_config();
    test_handling_and_radix_helpers();
    test_pi_compat_and_tool_images();

    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
